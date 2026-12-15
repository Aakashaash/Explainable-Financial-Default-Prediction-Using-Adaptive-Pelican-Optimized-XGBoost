
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

file_path = "accepted_2007_to_2018Q4.csv"

df = pd.read_csv(file_path, low_memory=False)

print("\n========== DATASET OVERVIEW ==========")
print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])
print("Total Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())

# ==========================================
# 2. IDENTIFY TARGET COLUMN
# ==========================================

target = "loan_status"

if target not in df.columns:
    raise ValueError("Target column loan_status not found!")

print("\n========== TARGET COLUMN ==========")
print("Target Column:", target)
print("\nAll Target Classes:")
print(df[target].value_counts(dropna=False))

# ==========================================
# 3. TARGET CLASS COUNT AND PERCENTAGE
# ==========================================

class_count = df[target].value_counts(dropna=False)
class_percentage = df[target].value_counts(
    normalize=True, dropna=False
) * 100

class_report = pd.DataFrame({
    "Class": class_count.index.astype(str),
    "Count": class_count.values,
    "Percentage": class_percentage.values
})

print("\n========== CLASS DISTRIBUTION ==========")
print(class_report.to_string(index=False))

class_report.to_csv("target_class_distribution.csv", index=False)

# ==========================================
# 4. BINARY TARGET CREATION
# ==========================================

# 0 = Non-default
# 1 = Default

target_mapping = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1
}

df["default_target"] = (
    df[target].astype("string").str.strip().map(target_mapping)
)

print("\n========== BINARY TARGET ==========")
print("Usable Records:", df["default_target"].notna().sum())
print("Excluded Records:", df["default_target"].isna().sum())

print("\nBinary Class Count:")
print(df["default_target"].value_counts(dropna=False))

print("\nBinary Class Percentage:")
print(
    df["default_target"].value_counts(normalize=True, dropna=False)
    .mul(100).round(2)
)

# ==========================================
# 5. FEATURE INFORMATION
# ==========================================

feature_columns = [
    col for col in df.columns
    if col not in [target, "default_target"]
]

feature_info = pd.DataFrame({
    "Feature_Name": feature_columns,
    "Data_Type": [df[c].dtype for c in feature_columns],
    "Missing_Count": [df[c].isnull().sum() for c in feature_columns],
    "Missing_Percentage": [
        df[c].isnull().mean() * 100 for c in feature_columns
    ],
    "Unique_Values": [df[c].nunique(dropna=True) for c in feature_columns]
})

# ==========================================
# 6. FEATURE DESCRIPTION DICTIONARY
# ==========================================

descriptions = {
    "id": "Unique loan record identifier",
    "member_id": "Borrower/member identifier",
    "loan_amnt": "Total loan amount requested",
    "funded_amnt": "Total amount funded to the borrower",
    "funded_amnt_inv": "Amount funded by investors",
    "term": "Loan repayment duration",
    "int_rate": "Annual loan interest rate",
    "installment": "Monthly loan repayment amount",
    "grade": "LendingClub assigned loan grade",
    "sub_grade": "Detailed loan risk sub-grade",
    "emp_title": "Borrower's employment designation",
    "emp_length": "Length of borrower employment",
    "home_ownership": "Borrower's home ownership status",
    "annual_inc": "Borrower's annual income",
    "verification_status": "Income verification status",
    "issue_d": "Date the loan was issued",
    "loan_status": "Loan repayment status; target variable",
    "pymnt_plan": "Indicates whether a payment plan exists",
    "url": "Loan record webpage URL",
    "desc": "Loan description provided by borrower",
    "purpose": "Purpose for which loan was requested",
    "title": "Borrower-provided loan title",
    "zip_code": "Borrower's partially masked ZIP code",
    "addr_state": "Borrower's state",
    "dti": "Debt-to-income ratio",
    "delinq_2yrs": "Number of delinquencies in past two years",
    "earliest_cr_line": "Date of earliest reported credit line",
    "fico_range_low": "Lower FICO score range at loan application",
    "fico_range_high": "Upper FICO score range at loan application",
    "inq_last_6mths": "Credit inquiries in previous six months",
    "mths_since_last_delinq": "Months since latest delinquency",
    "mths_since_last_record": "Months since latest public record",
    "open_acc": "Number of open credit accounts",
    "pub_rec": "Number of derogatory public records",
    "revol_bal": "Total revolving credit balance",
    "revol_util": "Revolving credit utilization percentage",
    "total_acc": "Total number of credit accounts",
    "initial_list_status": "Initial loan listing status",
    "out_prncp": "Remaining outstanding principal",
    "out_prncp_inv": "Outstanding principal funded by investors",
    "total_pymnt": "Total payments received",
    "total_pymnt_inv": "Total investor-funded loan payments received",
    "total_rec_prncp": "Total principal amount received",
    "total_rec_int": "Total interest received",
    "total_rec_late_fee": "Total late fees received",
    "recoveries": "Post-charge-off recovery amount",
    "collection_recovery_fee": "Collection recovery fees",
    "last_pymnt_d": "Date of most recent payment",
    "last_pymnt_amnt": "Amount of most recent payment",
    "next_pymnt_d": "Date of next scheduled payment",
    "last_credit_pull_d": "Date of latest credit bureau inquiry",
    "last_fico_range_high": "Latest upper FICO score range",
    "last_fico_range_low": "Latest lower FICO score range",
    "collections_12_mths_ex_med": "Collections in past 12 months excluding medical",
    "mths_since_last_major_derog": "Months since latest major derogatory record",
    "policy_code": "LendingClub underwriting policy code",
    "application_type": "Individual or joint loan application",
    "annual_inc_joint": "Combined annual income for joint applicants",
    "dti_joint": "Combined debt-to-income ratio",
    "verification_status_joint": "Joint applicants' income verification status",
    "acc_now_delinq": "Number of accounts currently delinquent",
    "tot_coll_amt": "Total collection amounts",
    "tot_cur_bal": "Total current credit account balance",
    "open_acc_6m": "Credit accounts opened in past six months",
    "open_act_il": "Open installment accounts",
    "open_il_12m": "Installment accounts opened in past 12 months",
    "open_il_24m": "Installment accounts opened in past 24 months",
    "mths_since_rcnt_il": "Months since most recent installment account",
    "total_bal_il": "Total installment account balance",
    "il_util": "Installment account utilization",
    "open_rv_12m": "Revolving accounts opened in past 12 months",
    "open_rv_24m": "Revolving accounts opened in past 24 months",
    "max_bal_bc": "Maximum balance on bankcard accounts",
    "all_util": "Overall credit utilization",
    "total_rev_hi_lim": "Total revolving credit limit",
    "inq_fi": "Finance-related credit inquiries",
    "total_cu_tl": "Number of finance trade lines",
    "inq_last_12m": "Credit inquiries in past 12 months",
    "acc_open_past_24mths": "Accounts opened in past 24 months",
    "avg_cur_bal": "Average current account balance",
    "bc_open_to_buy": "Available bankcard credit",
    "bc_util": "Bankcard utilization percentage",
    "chargeoff_within_12_mths": "Charge-offs in past 12 months",
    "delinq_amnt": "Amount currently delinquent",
    "mo_sin_old_il_acct": "Months since oldest installment account opened",
    "mo_sin_old_rev_tl_op": "Months since oldest revolving account opened",
    "mo_sin_rcnt_rev_tl_op": "Months since most recent revolving account opened",
    "mo_sin_rcnt_tl": "Months since most recent account opened",
    "mort_acc": "Number of mortgage accounts",
    "mths_since_recent_bc": "Months since recent bankcard account",
    "mths_since_recent_bc_dlq": "Months since recent bankcard delinquency",
    "mths_since_recent_inq": "Months since recent credit inquiry",
    "mths_since_recent_revol_delinq": "Months since recent revolving delinquency",
    "num_accts_ever_120_pd": "Accounts ever 120 or more days past due",
    "num_actv_bc_tl": "Active bankcard accounts",
    "num_actv_rev_tl": "Active revolving accounts",
    "num_bc_sats": "Satisfactory bankcard accounts",
    "num_bc_tl": "Total bankcard accounts",
    "num_il_tl": "Total installment accounts",
    "num_op_rev_tl": "Open revolving accounts",
    "num_rev_accts": "Total revolving accounts",
    "num_rev_tl_bal_gt_0": "Revolving accounts with balance above zero",
    "num_sats": "Satisfactory credit accounts",
    "num_tl_120dpd_2m": "Accounts 120 days past due in recent two months",
    "num_tl_30dpd": "Accounts 30 days past due",
    "num_tl_90g_dpd_24m": "Accounts 90 or more days past due in 24 months",
    "num_tl_op_past_12m": "Accounts opened in past 12 months",
    "pct_tl_nvr_dlq": "Percentage of accounts never delinquent",
    "percent_bc_gt_75": "Percentage of bankcards above 75% utilization",
    "pub_rec_bankruptcies": "Number of public-record bankruptcies",
    "tax_liens": "Number of tax liens",
    "tot_hi_cred_lim": "Total high credit limit",
    "total_bal_ex_mort": "Total balance excluding mortgage",
    "total_bc_limit": "Total bankcard credit limit",
    "total_il_high_credit_limit": "Total installment high credit limit",
    "revol_bal_joint": "Combined revolving balance of joint applicants",
    "sec_app_fico_range_low": "Secondary applicant lower FICO range",
    "sec_app_fico_range_high": "Secondary applicant upper FICO range",
    "sec_app_earliest_cr_line": "Secondary applicant earliest credit line date",
    "sec_app_inq_last_6mths": "Secondary applicant inquiries in past six months",
    "sec_app_mort_acc": "Secondary applicant mortgage accounts",
    "sec_app_open_acc": "Secondary applicant open accounts",
    "sec_app_revol_util": "Secondary applicant revolving utilization",
    "sec_app_open_act_il": "Secondary applicant open installment accounts",
    "sec_app_num_rev_accts": "Secondary applicant revolving accounts",
    "sec_app_chargeoff_within_12_mths": "Secondary applicant charge-offs in past 12 months",
    "sec_app_collections_12_mths_ex_med": "Secondary applicant collections excluding medical",
    "sec_app_mths_since_last_major_derog": "Secondary applicant months since major derogatory record",
    "hardship_flag": "Indicates whether borrower has a hardship plan",
    "hardship_type": "Type of hardship program",
    "hardship_reason": "Reason for hardship",
    "hardship_status": "Current hardship plan status",
    "deferral_term": "Length of payment deferral",
    "hardship_amount": "Hardship payment amount",
    "hardship_start_date": "Hardship plan start date",
    "hardship_end_date": "Hardship plan end date",
    "payment_plan_start_date": "Date payment plan started",
    "hardship_length": "Duration of hardship plan",
    "hardship_dpd": "Days past due under hardship plan",
    "hardship_loan_status": "Loan status during hardship plan",
    "orig_projected_additional_accrued_interest": "Projected additional interest under hardship",
    "hardship_payoff_balance_amount": "Payoff balance under hardship",
    "hardship_last_payment_amount": "Last payment under hardship plan",
    "disbursement_method": "Method used to disburse loan funds",
    "debt_settlement_flag": "Indicates whether debt settlement occurred",
    "debt_settlement_flag_date": "Date debt settlement flag was recorded",
    "settlement_status": "Debt settlement status",
    "settlement_date": "Date of debt settlement",
    "settlement_amount": "Amount paid through settlement",
    "settlement_percentage": "Settlement amount as percentage of debt",
    "settlement_term": "Duration of debt settlement plan"
}

feature_info["Description"] = feature_info["Feature_Name"].map(
    descriptions
).fillna("See column name and LendingClub data dictionary")

feature_info = feature_info[
    [
        "Feature_Name",
        "Description",
        "Data_Type",
        "Missing_Count",
        "Missing_Percentage",
        "Unique_Values"
    ]
]

print("\n========== ALL FEATURE INFORMATION ==========")
print(feature_info.to_string(index=False))

feature_info.to_csv("all_feature_information.csv", index=False)

# ==========================================
# 7. NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

numerical_features = df[feature_columns].select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = df[feature_columns].select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\n========== NUMERICAL FEATURES ==========")
print("Total:", len(numerical_features))
print(numerical_features)

print("\n========== CATEGORICAL FEATURES ==========")
print("Total:", len(categorical_features))
print(categorical_features)

pd.Series(numerical_features, name="Numerical_Features").to_csv(
    "numerical_features.csv", index=False
)

pd.Series(categorical_features, name="Categorical_Features").to_csv(
    "categorical_features.csv", index=False
)

# ==========================================
# 8. UNIQUE VALUES OF CATEGORICAL FEATURES
# ==========================================

print("\n========== CATEGORICAL FEATURE VALUES ==========")

for col in categorical_features:
    print("\nFeature:", col)
    print("Unique Values:", df[col].nunique(dropna=True))
    print(df[col].value_counts(dropna=False).head(20))

# ==========================================
# 9. MISSING VALUE ANALYSIS
# ==========================================

missing_report = pd.DataFrame({
    "Feature": df.columns,
    "Missing_Count": df.isnull().sum().values,
    "Missing_Percentage": (
        df.isnull().mean().values * 100
    )
})

missing_report = missing_report.sort_values(
    by="Missing_Percentage",
    ascending=False
)

print("\n========== MISSING VALUE REPORT ==========")
print(missing_report.to_string(index=False))

missing_report.to_csv("missing_value_report.csv", index=False)

# ==========================================
# 10. IDENTIFY POTENTIAL DATA LEAKAGE
# ==========================================

# These fields describe loan performance or outcomes
# occurring after loan issuance.

post_loan_features = [
    "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d",
    "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "hardship_flag",
    "hardship_type", "hardship_reason",
    "hardship_status", "deferral_term",
    "hardship_amount", "hardship_start_date",
    "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd",
    "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date",
    "settlement_amount", "settlement_percentage",
    "settlement_term"
]

identifier_features = [
    "id", "member_id", "url", "desc", "title"
]

available_post_loan = [
    c for c in post_loan_features if c in df.columns
]

available_identifiers = [
    c for c in identifier_features if c in df.columns
]

print("\n========== POTENTIAL DATA LEAKAGE ==========")
print(available_post_loan)

print("\n========== IDENTIFIER / TEXT COLUMNS ==========")
print(available_identifiers)

# ==========================================
# 11. TARGET CLASS VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x=target,
    order=df[target].value_counts().index
)

plt.title("LendingClub Loan Status Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("loan_status_distribution.png", dpi=300)
plt.show()

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")
print("Dataset Rows:", len(df))
print("Dataset Columns:", len(df.columns))
print("Target Column:", target)
print("Total Target Classes:", df[target].nunique(dropna=True))
print("Numerical Features:", len(numerical_features))
print("Categorical Features:", len(categorical_features))
print("Missing Values:", df.isnull().sum().sum())
print("Potential Post-Loan Leakage Columns:",
      len(available_post_loan))

print("\nAnalysis completed successfully!")
print("Check the generated CSV reports and graph.")
