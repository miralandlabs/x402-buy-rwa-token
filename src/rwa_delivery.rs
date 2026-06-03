//! RWA token delivery instruction builder (Token-2022 + transfer hooks).
//!
//! Builds idempotent ATA creation and `TransferChecked` (optionally with
//! transfer fee) instructions for catalog-configured Token-2022 mints, including
//! extra accounts required by Transfer Hook extensions.

use {
    solana_client::nonblocking::rpc_client::RpcClient,
    solana_sdk::{instruction::Instruction, pubkey::Pubkey},
    spl_token_2022::{
        extension::{
            transfer_fee::TransferFeeConfig, BaseStateWithExtensions, StateWithExtensions,
        },
        offchain::{AccountDataResult, AccountFetchError},
        state::Mint,
    },
    std::{fmt, sync::Arc},
};

/// Inputs for building delivery instructions. Source/dest ATAs are resolved by
/// the caller (catalog override or derivation with the correct token program).
pub struct DeliveryParams<'a> {
    pub seller_pubkey: &'a Pubkey,
    pub recipient_owner: &'a Pubkey,
    pub source_ata: &'a Pubkey,
    pub dest_ata: &'a Pubkey,
    pub mint: &'a Pubkey,
    pub token_program: &'a Pubkey,
    pub deliver_amount_raw: u64,
    pub decimals: u8,
}

#[derive(Debug)]
pub enum RwaDeliveryError {
    Rpc(String),
    Instruction(String),
    MintParse(String),
    TransferFee(String),
}

impl fmt::Display for RwaDeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rpc(msg) => write!(f, "rpc error: {}", msg),
            Self::Instruction(msg) => write!(f, "instruction build failed: {}", msg),
            Self::MintParse(msg) => write!(f, "mint parse failed: {}", msg),
            Self::TransferFee(msg) => write!(f, "transfer fee calculation failed: {}", msg),
        }
    }
}

impl std::error::Error for RwaDeliveryError {}

/// Build `[create_ata_idempotent, transfer_checked]` for an RWA delivery.
pub async fn build_delivery_instructions(
    rpc: &Arc<RpcClient>,
    params: DeliveryParams<'_>,
) -> Result<Vec<Instruction>, RwaDeliveryError> {
    let create_ata_ix =
        spl_associated_token_account::instruction::create_associated_token_account_idempotent(
            params.seller_pubkey,
            params.recipient_owner,
            params.mint,
            params.token_program,
        );

    let transfer_ix = build_transfer_ix(rpc, &params).await?;

    Ok(vec![create_ata_ix, transfer_ix])
}

async fn build_transfer_ix(
    rpc: &Arc<RpcClient>,
    params: &DeliveryParams<'_>,
) -> Result<Instruction, RwaDeliveryError> {
    if *params.token_program == spl_token::ID {
        return spl_token::instruction::transfer_checked(
            params.token_program,
            params.source_ata,
            params.mint,
            params.dest_ata,
            params.seller_pubkey,
            &[],
            params.deliver_amount_raw,
            params.decimals,
        )
        .map_err(|e| RwaDeliveryError::Instruction(e.to_string()));
    }

    let fetch = rpc_account_fetcher(rpc.clone());

    let mint_account = rpc
        .get_account(params.mint)
        .await
        .map_err(|e| RwaDeliveryError::Rpc(e.to_string()))?;
    let mint_state = StateWithExtensions::<Mint>::unpack(&mint_account.data)
        .map_err(|e| RwaDeliveryError::MintParse(e.to_string()))?;

    if mint_state
        .get_extension::<TransferFeeConfig>()
        .is_ok()
    {
        let fee_config = mint_state
            .get_extension::<TransferFeeConfig>()
            .map_err(|e| RwaDeliveryError::MintParse(e.to_string()))?;
        let epoch = rpc
            .get_epoch_info()
            .await
            .map_err(|e| RwaDeliveryError::Rpc(e.to_string()))?
            .epoch;
        let (pre_fee_amount, fee) =
            transfer_fee_amounts(fee_config, epoch, params.deliver_amount_raw)?;

        spl_token_2022::offchain::create_transfer_checked_with_fee_instruction_with_extra_metas(
            params.token_program,
            params.source_ata,
            params.mint,
            params.dest_ata,
            params.seller_pubkey,
            &[],
            pre_fee_amount,
            params.decimals,
            fee,
            fetch,
        )
        .await
        .map_err(map_account_fetch_error)
    } else {
        spl_token_2022::offchain::create_transfer_checked_instruction_with_extra_metas(
            params.token_program,
            params.source_ata,
            params.mint,
            params.dest_ata,
            params.seller_pubkey,
            &[],
            params.deliver_amount_raw,
            params.decimals,
            fetch,
        )
        .await
        .map_err(map_account_fetch_error)
    }
}

fn rpc_account_fetcher(
    rpc: Arc<RpcClient>,
) -> impl Fn(Pubkey) -> std::pin::Pin<Box<dyn std::future::Future<Output = AccountDataResult> + Send>>
{
    move |address: Pubkey| {
        let rpc = rpc.clone();
        Box::pin(async move {
            match rpc.get_account(&address).await {
                Ok(account) => Ok(Some(account.data)),
                Err(e) => Err(Box::new(e) as AccountFetchError),
            }
        })
    }
}

fn map_account_fetch_error(e: AccountFetchError) -> RwaDeliveryError {
    RwaDeliveryError::Instruction(e.to_string())
}

/// Compute gross debit `(pre_fee_amount, fee)` so the recipient nets
/// `deliver_amount_raw` after epoch transfer fees.
pub fn transfer_fee_amounts(
    config: &TransferFeeConfig,
    epoch: u64,
    deliver_amount_raw: u64,
) -> Result<(u64, u64), RwaDeliveryError> {
    let epoch_fee = config.get_epoch_fee(epoch);
    let pre_fee_amount = epoch_fee
        .calculate_pre_fee_amount(deliver_amount_raw)
        .ok_or_else(|| {
            RwaDeliveryError::TransferFee(format!(
                "calculate_pre_fee_amount overflow for deliver_amount_raw={}",
                deliver_amount_raw
            ))
        })?;
    let fee = config
        .calculate_epoch_fee(epoch, pre_fee_amount)
        .ok_or_else(|| {
            RwaDeliveryError::TransferFee(format!(
                "calculate_epoch_fee overflow for pre_fee_amount={}",
                pre_fee_amount
            ))
        })?;
    Ok((pre_fee_amount, fee))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spl_token_2022::extension::transfer_fee::TransferFee;

    fn sample_transfer_fee_config(fee_bps: u16, max_fee: u64) -> TransferFeeConfig {
        TransferFeeConfig {
            transfer_fee_config_authority: Default::default(),
            withdraw_withheld_authority: Default::default(),
            withheld_amount: Default::default(),
            older_transfer_fee: TransferFee {
                epoch: 0.into(),
                maximum_fee: max_fee.into(),
                transfer_fee_basis_points: fee_bps.into(),
            },
            newer_transfer_fee: TransferFee {
                epoch: 0.into(),
                maximum_fee: max_fee.into(),
                transfer_fee_basis_points: fee_bps.into(),
            },
        }
    }

    #[test]
    fn transfer_fee_amounts_zero_fee_is_identity() {
        let config = sample_transfer_fee_config(0, 0);
        let (pre, fee) = transfer_fee_amounts(&config, 0, 1_000_000).unwrap();
        assert_eq!(pre, 1_000_000);
        assert_eq!(fee, 0);
    }

    #[test]
    fn transfer_fee_amounts_inverts_ten_percent_fee() {
        let config = sample_transfer_fee_config(1_000, u64::MAX);
        let deliver = 900u64;
        let (pre, fee) = transfer_fee_amounts(&config, 0, deliver).unwrap();
        assert_eq!(fee, 100);
        assert_eq!(pre, deliver + fee);
    }
}
