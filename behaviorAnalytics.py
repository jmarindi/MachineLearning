"""
Behavioral Risk Factor Analysis - Enhanced Version
Modified by: Joseph Marindi
ADMno: SDS6/46284/2024
Main Author: Evans Kirimi
Description: Comprehensive analysis of behavioral risk factor survey data with enhanced visualizations
Dataset: Behavioral Risk Factor Surveillance System (BRFSS) 2015 data
"""

# %% [markdown]
# # Behavioral Risk Factor Analysis - Enhanced Version
# 
# ## Project Overview
# This notebook analyzes the Behavioral Risk Factor Surveillance System (BRFSS) 2015 dataset
# to identify patterns and relationships between various health behaviors, demographics,
# and hypertension (high blood pressure) status.
# 
# ### Key Objectives:
# 1. Load and explore the BRFSS dataset
# 2. Clean and preprocess data for analysis
# 3. Analyze relationships between smoking, education, employment, and hypertension
# 4. Create comprehensive visualizations
# 5. Prepare data for predictive modeling
# 
# ### Target Variable: BPHIGH4 (High Blood Pressure)
# - 1 = Yes, told had high blood pressure
# - 2 = No
# - 3 = Borderline high blood pressure
# - 7 = Don't know/Not sure
# - 9 = Refused

# %% [markdown]
# ## 1. Environment Setup and Data Loading

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

# Set display options for better readability
pd.set_option('display.max_columns', 100)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 1000)
warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

print("Environment setup complete. All necessary libraries imported.")

# %%
def setup_environment():
    """
    Set up the working environment and determine data path
    Returns appropriate path for Colab or local environment
    """
    try:
        from google.colab import drive
        IN_COLAB = True
        print("Running in Google Colab environment")
        drive.mount('/content/drive')
        # Colab path - update with your specific folder structure
        data_path = '/content/drive/MyDrive/Health_Data_Analytics/'
    except ImportError:
        IN_COLAB = False
        print("Running in local environment")
        # Local path - modify to your actual path
        data_path = 'D:\\MscDataSc\\SEMESTER 3\\Health Data Analytics\\'
    
    print(f"Data path set to: {data_path}")
    return data_path, IN_COLAB

# Execute environment setup
DATA_PATH, IN_COLAB = setup_environment()

# %%
# Define the specific data file path
file_name = 'behavioral risk factor analysis.csv'
full_path = DATA_PATH + file_name
print(f"Loading data from: {full_path}")

# Load the dataset
try:
    # Load entire dataset
    data = pd.read_csv(full_path)
    print("✅ Data loaded successfully!")
except FileNotFoundError:
    print(f"❌ Error: File not found at {full_path}")
    print("Please check the file path and try again.")
except Exception as e:
    print(f"❌ Error loading data: {str(e)}")

# %% [markdown]
# ## 2. Initial Data Exploration

# %%
def explore_dataset(df):
    """
    Perform comprehensive exploration of the dataset
    """
    print("=" * 80)
    print("DATASET EXPLORATION SUMMARY")
    print("=" * 80)
    
    # Basic information
    print(f"\n1. DATASET DIMENSIONS:")
    print(f"   • Rows: {df.shape[0]:,}")
    print(f"   • Columns: {df.shape[1]}")
    
    # Column information
    print(f"\n2. COLUMN TYPES:")
    print(df.dtypes.value_counts())
    
    # Missing values analysis
    print(f"\n3. MISSING VALUES ANALYSIS:")
    missing_values = df.isnull().sum()
    missing_percentage = (missing_values / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Missing Values': missing_values,
        'Percentage': missing_percentage
    }).sort_values('Missing Values', ascending=False)
    
    print(f"   Total columns with missing values: {(missing_df['Missing Values'] > 0).sum()}")
    print(f"   Columns with >30% missing values:")
    high_missing = missing_df[missing_df['Percentage'] > 30]
    print(high_missing[['Percentage']].head(10))
    
    # Display first few rows
    print(f"\n4. SAMPLE DATA (First 5 rows):")
    display(df.head())
    
    # Statistical summary
    print(f"\n5. STATISTICAL SUMMARY FOR NUMERICAL COLUMNS:")
    display(df.describe())
    
    print(f"\n6. STATISTICAL SUMMARY FOR CATEGORICAL COLUMNS:")
    display(df.describe(include=['object']))

# Perform exploration
explore_dataset(data)

# %% [markdown]
# ## 3. Feature Selection and Subsetting

# %%
# Select relevant features for analysis
selected_features = [
    '_STATE',         # State code
    'NUMADULT',       # Number of adults in household
    'PHYSHLTH',       # Number of days physical health not good
    'EDUCA',          # Education level
    'RENTHOM1',       # Home ownership status
    'SMOKDAY2',       # Frequency of smoking
    'EMPLOY1',        # Employment status
    'BPHIGH4'         # High blood pressure diagnosis
]

print("Selected features for analysis:")
for i, feature in enumerate(selected_features, 1):
    print(f"{i:2}. {feature}")

# Create subset dataframe
df = data[selected_features].copy()
print(f"\nSubset created with shape: {df.shape}")

# %% [markdown]
# ## 4. Data Dictionary for Selected Features

# %%
# Define data dictionaries for better understanding
data_dictionaries = {
    '_STATE': {
        'description': 'State FIPS code',
        'values': '1-56 (including territories)'
    },
    'NUMADULT': {
        'description': 'Number of adults in household (18+)',
        'values': '1-8: Number of adults, 77: Don\'t know/Not sure, 99: Refused'
    },
    'PHYSHLTH': {
        'description': 'Number of days physical health was not good in past 30 days',
        'values': '1-30: Number of days, 88: None, 77: Don\'t know/Not sure, 99: Refused'
    },
    'EDUCA': {
        'description': 'Education level',
        'values': '1: Never attended, 2: Grades 1-8, 3: Grades 9-11, 4: Grade 12/GED, 5: College 1-3 years, 6: College 4+ years, 9: Refused'
    },
    'RENTHOM1': {
        'description': 'Home ownership status',
        'values': '1: Own, 2: Rent, 3: Other arrangement, 7: Don\'t know/Not sure, 9: Refused'
    },
    'SMOKDAY2': {
        'description': 'Frequency of smoking among everyday/someday smokers',
        'values': '1: Every day, 2: Some days, 3: Not at all, 7: Don\'t know/Not sure, 9: Refused'
    },
    'EMPLOY1': {
        'description': 'Employment status',
        'values': '1: Employed, 2: Self-employed, 3: Out of work >1 year, 4: Out of work <1 year, 5: Homemaker, 6: Student, 7: Retired, 8: Unable to work, 9: Refused'
    },
    'BPHIGH4': {
        'description': 'Ever told you had high blood pressure',
        'values': '1: Yes, 2: No, 3: Borderline, 7: Don\'t know/Not sure, 9: Refused'
    }
}

print("DATA DICTIONARY FOR SELECTED FEATURES")
print("=" * 80)
for feature, info in data_dictionaries.items():
    print(f"\n{feature}:")
    print(f"  Description: {info['description']}")
    print(f"  Possible Values: {info['values']}")

# %% [markdown]
# ## 5. Data Preprocessing and Cleaning

# %%
def clean_and_preprocess(df):
    """
    Clean and preprocess the dataset for analysis
    """
    print("Starting data cleaning and preprocessing...")
    df_clean = df.copy()
    
    # 1. Handle target variable (BPHIGH4)
    print("\n1. Processing target variable (BPHIGH4):")
    # Keep only Yes (1) and No (3 -> convert to 0) for binary classification
    original_count = len(df_clean)
    df_clean = df_clean[df_clean['BPHIGH4'].isin([1, 3])].copy()
    filtered_count = len(df_clean)
    print(f"   • Kept only rows with BPHIGH4 = 1 (Yes) or 3 (No)")
    print(f"   • Removed {original_count - filtered_count:,} rows")
    
    # Convert BPHIGH4 to binary (1=Yes, 0=No)
    df_clean['BPHIGH4'] = df_clean['BPHIGH4'].apply(lambda x: 1 if x == 1 else 0)
    print(f"   • Converted to binary: 1=Hypertension, 0=No Hypertension")
    
    # 2. Handle missing values in NUMADULT
    print("\n2. Checking NUMADULT for missing values:")
    num_missing = df_clean['NUMADULT'].isnull().sum()
    if num_missing > 0:
        print(f"   • Found {num_missing} missing values, removing...")
        df_clean = df_clean[df_clean['NUMADULT'].notna()].copy()
    else:
        print("   • No missing values in NUMADULT")
    
    # 3. Handle SMOKDAY2 (smoking frequency)
    print("\n3. Processing SMOKDAY2 (smoking frequency):")
    # Show value distribution before imputation
    print("   Value distribution before processing:")
    smoke_dist = df_clean['SMOKDAY2'].value_counts(dropna=False)
    for val, count in smoke_dist.items():
        percentage = (count / len(df_clean)) * 100
        print(f"     {val}: {count:,} ({percentage:.1f}%)")
    
    # Impute missing values with 0 (Not at all)
    missing_smoke = df_clean['SMOKDAY2'].isnull().sum()
    df_clean['SMOKDAY2'] = df_clean['SMOKDAY2'].fillna(0)
    print(f"   • Imputed {missing_smoke:,} missing values with 0 (Not at all)")
    
    # 4. Create label column for classification
    print("\n4. Creating label column for modeling:")
    df_clean['label'] = df_clean['BPHIGH4'].astype('int')
    df_clean['label'] = df_clean['label'].astype('category')
    df_clean.drop(columns=['BPHIGH4'], inplace=True)
    print("   • Created 'label' column for classification")
    print("   • Removed original 'BPHIGH4' column")
    
    print(f"\n✅ Cleaning complete! Final dataset shape: {df_clean.shape}")
    return df_clean

# Apply cleaning
df_clean = clean_and_preprocess(df)

# %% [markdown]
# ## 6. Exploratory Data Analysis (EDA) with Enhanced Visualizations

# %%
def create_distribution_plots(df):
    """
    Create enhanced distribution plots for key variables
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle('Distribution of Key Variables', fontsize=20, fontweight='bold')
    
    # 1. Hypertension Distribution
    ax1 = axes[0, 0]
    label_counts = df['label'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4']
    wedges, texts, autotexts = ax1.pie(
        label_counts.values,
        labels=['No Hypertension', 'Hypertension'],
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        explode=(0.05, 0.05)
    )
    ax1.set_title('Hypertension Distribution', fontsize=14, fontweight='bold')
    plt.setp(autotexts, size=12, weight="bold", color='white')
    
    # 2. Number of Adults Distribution
    ax2 = axes[0, 1]
    adult_counts = df['NUMADULT'].value_counts().sort_index()
    bars = ax2.bar(adult_counts.index.astype(str), adult_counts.values, 
                   color='#45B7D1', edgecolor='black')
    ax2.set_title('Number of Adults in Household', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Number of Adults')
    ax2.set_ylabel('Count')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}', ha='center', va='bottom', fontsize=10)
    
    # 3. Education Level Distribution
    ax3 = axes[1, 0]
    education_labels = {
        1: 'Never attended',
        2: 'Grades 1-8',
        3: 'Grades 9-11',
        4: 'High School/GED',
        5: 'Some College',
        6: 'College Grad+',
        9: 'Refused'
    }
    educ_counts = df['EDUCA'].value_counts().sort_index()
    educ_labels_display = [education_labels.get(x, f'Code {x}') for x in educ_counts.index]
    
    bars = ax3.barh(range(len(educ_counts)), educ_counts.values, 
                   color='#96CEB4', edgecolor='black')
    ax3.set_yticks(range(len(educ_counts)))
    ax3.set_yticklabels(educ_labels_display)
    ax3.set_title('Education Level Distribution', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Count')
    ax3.invert_yaxis()  # Highest values on top
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax3.text(width + max(educ_counts.values)*0.01, bar.get_y() + bar.get_height()/2.,
                f'{int(width):,}', va='center', fontsize=10)
    
    # 4. Smoking Frequency Distribution
    ax4 = axes[1, 1]
    smoke_labels = {
        0: 'Not at all',
        1: 'Every day',
        2: 'Some days',
        3: 'Unknown/Refused'
    }
    smoke_counts = df['SMOKDAY2'].value_counts().sort_index()
    smoke_labels_display = [smoke_labels.get(x, f'Code {x}') for x in smoke_counts.index]
    
    colors_smoke = ['#FFEAA7', '#FF6B6B', '#FDCB6E', '#636E72']
    wedges, texts, autotexts = ax4.pie(
        smoke_counts.values,
        labels=smoke_labels_display,
        autopct='%1.1f%%',
        colors=colors_smoke,
        startangle=90
    )
    ax4.set_title('Smoking Frequency Distribution', fontsize=14, fontweight='bold')
    
    # 5. Employment Status Distribution
    ax5 = axes[2, 0]
    employment_labels = {
        1: 'Employed',
        2: 'Self-employed',
        3: 'Unemployed >1yr',
        4: 'Unemployed <1yr',
        5: 'Homemaker',
        6: 'Student',
        7: 'Retired',
        8: 'Unable to work',
        9: 'Refused'
    }
    emp_counts = df['EMPLOY1'].value_counts().sort_index()
    emp_labels_display = [employment_labels.get(x, f'Code {x}') for x in emp_counts.index]
    
    ax5.bar(emp_labels_display, emp_counts.values, color='#DDA0DD', edgecolor='black')
    ax5.set_title('Employment Status Distribution', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Employment Status')
    ax5.set_ylabel('Count')
    ax5.tick_params(axis='x', rotation=45, ha='right')
    ax5.grid(True, alpha=0.3)
    
    # 6. Home Ownership Distribution
    ax6 = axes[2, 1]
    home_labels = {
        1: 'Own',
        2: 'Rent',
        3: 'Other',
        9: 'Refused'
    }
    home_counts = df['RENTHOM1'].value_counts().sort_index()
    home_labels_display = [home_labels.get(x, f'Code {x}') for x in home_counts.index]
    
    colors_home = ['#55efc4', '#81ecec', '#74b9ff', '#a29bfe']
    wedges, texts, autotexts = ax6.pie(
        home_counts.values,
        labels=home_labels_display,
        autopct='%1.1f%%',
        colors=colors_home,
        startangle=90,
        explode=[0.05] * len(home_counts)
    )
    ax6.set_title('Home Ownership Status', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    plt.show()

# Generate distribution plots
create_distribution_plots(df_clean)

# %% [markdown]
# ## 7. Correlation and Relationship Analysis

# %%
def analyze_correlations(df):
    """
    Analyze correlations and relationships between variables
    """
    print("CORRELATION AND RELATIONSHIP ANALYSIS")
    print("=" * 80)
    
    # Calculate correlation matrix for numerical variables
    numerical_cols = ['NUMADULT', 'PHYSHLTH', 'EDUCA', 'SMOKDAY2', 'EMPLOY1']
    corr_matrix = df[numerical_cols + ['label']].corr()
    
    # Create correlation heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix of Numerical Variables', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    # Print key correlations with hypertension
    print("\nKey Correlations with Hypertension (label):")
    hypertension_corr = corr_matrix['label'].sort_values(ascending=False)
    for var, corr in hypertension_corr.items():
        if var != 'label':
            print(f"  • {var}: {corr:.3f}")
    
    # Create relationship plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Relationships with Hypertension Status', fontsize=18, fontweight='bold')
    
    # 1. Hypertension by Education Level
    ax1 = axes[0, 0]
    education_labels = {
        1: 'Never',
        2: 'G1-8',
        3: 'G9-11',
        4: 'HS/GED',
        5: 'Some College',
        6: 'College+',
        9: 'Refused'
    }
    
    educ_hypertension = df.groupby('EDUCA')['label'].mean().sort_index()
    educ_labels_display = [education_labels.get(x, f'Code {x}') for x in educ_hypertension.index]
    
    bars = ax1.bar(educ_labels_display, educ_hypertension.values * 100, 
                   color='#3498db', edgecolor='black')
    ax1.set_title('Hypertension Prevalence by Education Level', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Education Level')
    ax1.set_ylabel('Hypertension Rate (%)')
    ax1.tick_params(axis='x', rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 2. Hypertension by Smoking Status
    ax2 = axes[0, 1]
    smoke_labels = {
        0: 'Non-smoker',
        1: 'Daily',
        2: 'Occasional',
        3: 'Unknown'
    }
    
    smoke_hypertension = df.groupby('SMOKDAY2')['label'].mean().sort_index()
    smoke_labels_display = [smoke_labels.get(x, f'Code {x}') for x in smoke_hypertension.index]
    
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#95a5a6']
    bars = ax2.bar(smoke_labels_display, smoke_hypertension.values * 100,
                   color=colors, edgecolor='black')
    ax2.set_title('Hypertension Prevalence by Smoking Status', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Smoking Status')
    ax2.set_ylabel('Hypertension Rate (%)')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 3. Hypertension by Number of Adults
    ax3 = axes[1, 0]
    adults_hypertension = df.groupby('NUMADULT')['label'].mean().sort_index()
    
    bars = ax3.bar(adults_hypertension.index.astype(str), 
                   adults_hypertension.values * 100,
                   color='#9b59b6', edgecolor='black')
    ax3.set_title('Hypertension Prevalence by Household Size', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Number of Adults in Household')
    ax3.set_ylabel('Hypertension Rate (%)')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # 4. Hypertension by Employment Status
    ax4 = axes[1, 1]
    employment_labels_short = {
        1: 'Emp',
        2: 'Self',
        3: 'Unemp>1y',
        4: 'Unemp<1y',
        5: 'Home',
        6: 'Student',
        7: 'Retired',
        8: 'Unable',
        9: 'Refused'
    }
    
    emp_hypertension = df.groupby('EMPLOY1')['label'].mean().sort_index()
    emp_labels_display = [employment_labels_short.get(x, f'C{x}') for x in emp_hypertension.index]
    
    bars = ax4.bar(emp_labels_display, emp_hypertension.values * 100,
                   color='#e67e22', edgecolor='black')
    ax4.set_title('Hypertension Prevalence by Employment Status', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Employment Status')
    ax4.set_ylabel('Hypertension Rate (%)')
    ax4.tick_params(axis='x', rotation=45, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()
    
    # Statistical tests for key relationships
    print("\nSTATISTICAL SIGNIFICANCE TESTS")
    print("-" * 40)
    
    # Chi-square test for categorical relationships
    from scipy.stats import chi2_contingency
    
    categorical_vars = ['EDUCA', 'SMOKDAY2', 'EMPLOY1', 'RENTHOM1']
    
    for var in categorical_vars:
        # Create contingency table
        contingency_table = pd.crosstab(df[var], df['label'])
        
        # Perform chi-square test
        chi2, p, dof, expected = chi2_contingency(contingency_table)
        
        print(f"\n{var} vs Hypertension:")
        print(f"  Chi-square statistic: {chi2:.3f}")
        print(f"  p-value: {p:.6f}")
        print(f"  Degrees of freedom: {dof}")
        
        if p < 0.05:
            print(f"  ✅ Statistically significant (p < 0.05)")
        else:
            print(f"  ❌ Not statistically significant")

# Perform correlation analysis
analyze_correlations(df_clean)

# %% [markdown]
# ## 8. Interactive Distribution Analysis

# %%
def create_interactive_distributions(df):
    """
    Create interactive-style distribution plots
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Interactive Distribution Analysis', fontsize=20, fontweight='bold')
    
    # 1. Box plot: Physical Health Days by Hypertension
    ax1 = axes[0, 0]
    # Filter out special codes (77, 88, 99)
    phys_data = df[~df['PHYSHLTH'].isin([77, 88, 99])].copy()
    
    # Create box plot
    box_data = [phys_data[phys_data['label'] == 0]['PHYSHLTH'],
                phys_data[phys_data['label'] == 1]['PHYSHLTH']]
    
    bp = ax1.boxplot(box_data, patch_artist=True, 
                    labels=['No Hypertension', 'Hypertension'])
    
    # Customize box colors
    colors = ['#2ecc71', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.set_title('Physical Health Days (Past 30 Days)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Number of Days')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Violin plot: Education Level by Hypertension
    ax2 = axes[0, 1]
    # Prepare data for violin plot
    violin_data = []
    labels = []
    for edu_level in sorted(df['EDUCA'].unique()):
        if edu_level != 9:  # Exclude 'Refused'
            violin_data.append(df[df['EDUCA'] == edu_level]['label'])
            labels.append(str(edu_level))
    
    vp = ax2.violinplot(violin_data, showmeans=True, showmedians=True)
    ax2.set_title('Education Level Distribution by Hypertension', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Education Level (Code)')
    ax2.set_ylabel('Hypertension (0=No, 1=Yes)')
    ax2.set_xticks(range(1, len(labels) + 1))
    ax2.set_xticklabels(labels)
    ax2.grid(True, alpha=0.3)
    
    # 3. Stacked bar: Home Ownership by Hypertension
    ax3 = axes[0, 2]
    home_data = pd.crosstab(df['RENTHOM1'], df['label'])
    home_data_percent = home_data.div(home_data.sum(axis=1), axis=0) * 100
    
    home_labels = ['Own', 'Rent', 'Other', 'Refused']
    bottom = np.zeros(len(home_data_percent))
    
    for i in range(2):
        ax3.bar(home_labels, home_data_percent[i], bottom=bottom, 
               label=f'Hypertension={i}', alpha=0.8)
        bottom += home_data_percent[i].values
    
    ax3.set_title('Home Ownership by Hypertension Status', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Home Ownership')
    ax3.set_ylabel('Percentage (%)')
    ax3.legend(title='Hypertension')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Scatter plot matrix (mini version)
    ax4 = axes[1, 0]
    sample_data = df.sample(min(500, len(df)))  # Sample for clarity
    
    scatter = ax4.scatter(sample_data['EDUCA'], sample_data['NUMADULT'],
                         c=sample_data['label'], cmap='coolwarm',
                         alpha=0.6, s=50, edgecolor='black', linewidth=0.5)
    
    ax4.set_title('Education vs Household Size (Colored by Hypertension)', 
                 fontsize=14, fontweight='bold')
    ax4.set_xlabel('Education Level (Code)')
    ax4.set_ylabel('Number of Adults')
    ax4.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Hypertension (0=No, 1=Yes)')
    
    # 5. Heatmap of Employment vs Smoking
    ax5 = axes[1, 1]
    emp_smoke_data = pd.crosstab(df['EMPLOY1'], df['SMOKDAY2'])
    
    im = ax5.imshow(emp_smoke_data.values, cmap='YlOrRd', aspect='auto')
    ax5.set_title('Employment vs Smoking Frequency', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Smoking Frequency (Code)')
    ax5.set_ylabel('Employment Status (Code)')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax5)
    cbar.set_label('Count')
    
    # 6. Donut chart: Dataset composition
    ax6 = axes[1, 2]
    # Calculate percentages
    total = len(df)
    hypertension_pct = df['label'].mean() * 100
    no_hypertension_pct = 100 - hypertension_pct
    
    sizes = [hypertension_pct, no_hypertension_pct]
    colors = ['#e74c3c', '#2ecc71']
    labels = [f'Hypertension\n{hypertension_pct:.1f}%', 
              f'No Hypertension\n{no_hypertension_pct:.1f}%']
    
    # Create donut chart
    wedges, texts = ax6.pie(sizes, colors=colors, startangle=90,
                           wedgeprops=dict(width=0.3, edgecolor='w'))
    
    # Add center text
    center_text = f'N = {total:,}\n'
    center_text += f'Hypertension: {int(df["label"].sum()):,}\n'
    center_text += f'No Hypertension: {int((df["label"] == 0).sum()):,}'
    
    ax6.text(0, 0, center_text, ha='center', va='center', 
            fontsize=10, fontweight='bold')
    
    ax6.set_title('Dataset Composition', fontsize=14, fontweight='bold')
    ax6.legend(wedges, labels, title="Categories", 
              loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.94)
    plt.show()

# Create interactive distributions
create_interactive_distributions(df_clean)

# %% [markdown]
# ## 9. Data Quality and Summary Statistics

# %%
def generate_summary_statistics(df):
    """
    Generate comprehensive summary statistics
    """
    print("COMPREHENSIVE SUMMARY STATISTICS")
    print("=" * 80)
    
    # Basic statistics
    print(f"\n1. DATASET OVERVIEW:")
    print(f"   • Total observations: {len(df):,}")
    print(f"   • Hypertension cases: {df['label'].sum():,} ({df['label'].mean()*100:.1f}%)")
    print(f"   • Non-hypertension cases: {(df['label'] == 0).sum():,} ({100 - df['label'].mean()*100:.1f}%)")
    
    # Feature statistics
    print(f"\n2. FEATURE STATISTICS:")
    features = ['NUMADULT', 'PHYSHLTH', 'EDUCA', 'SMOKDAY2', 'EMPLOY1', 'RENTHOM1']
    
    for feature in features:
        print(f"\n   {feature}:")
        unique_values = df[feature].nunique()
        print(f"     • Unique values: {unique_values}")
        print(f"     • Most common value: {df[feature].mode().iloc[0]} "
              f"(count: {df[feature].value_counts().iloc[0]:,})")
        
        if df[feature].dtype in ['int64', 'float64']:
            print(f"     • Mean: {df[feature].mean():.2f}")
            print(f"     • Median: {df[feature].median():.2f}")
            print(f"     • Std Dev: {df[feature].std():.2f}")
            print(f"     • Range: {df[feature].min()} to {df[feature].max()}")
    
    # Data quality metrics
    print(f"\n3. DATA QUALITY METRICS:")
    missing_total = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    missing_percentage = (missing_total / total_cells) * 100
    
    print(f"   • Total missing values: {missing_total:,}")
    print(f"   • Missing percentage: {missing_percentage:.4f}%")
    print(f"   • Complete cases: {(~df.isnull().any(axis=1)).sum():,} "
          f"({(~df.isnull().any(axis=1)).sum()/len(df)*100:.1f}%)")
    
    # Hypertension rates by category
    print(f"\n4. HYPERTENSION PREVALENCE BY CATEGORY:")
    
    # By smoking
    print(f"\n   By Smoking Status:")
    for smoke_code in sorted(df['SMOKDAY2'].unique()):
        subset = df[df['SMOKDAY2'] == smoke_code]
        if len(subset) > 0:
            rate = subset['label'].mean() * 100
            smoke_label = {0: 'Non-smoker', 1: 'Daily', 2: 'Occasional', 3: 'Unknown'}.get(smoke_code, f'Code {smoke_code}')
            print(f"     • {smoke_label}: {rate:.1f}% (n={len(subset):,})")
    
    # By education
    print(f"\n   By Education Level:")
    for edu_code in sorted(df['EDUCA'].unique()):
        subset = df[df['EDUCA'] == edu_code]
        if len(subset) > 0:
            rate = subset['label'].mean() * 100
            edu_label = {1: 'Never attended', 2: 'Grades 1-8', 3: 'Grades 9-11', 
                        4: 'High School', 5: 'Some College', 6: 'College+',
                        9: 'Refused'}.get(edu_code, f'Code {edu_code}')
            print(f"     • {edu_label}: {rate:.1f}% (n={len(subset):,})")
    
    # Save summary to file
    summary_file = 'data_summary.txt'
    with open(summary_file, 'w') as f:
        f.write("BEHAVIORAL RISK FACTOR ANALYSIS - SUMMARY REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Dataset dimensions: {df.shape}\n")
        f.write(f"Total observations: {len(df):,}\n")
        f.write(f"Hypertension prevalence: {df['label'].mean()*100:.1f}%\n\n")
        
        f.write("Feature Statistics:\n")
        f.write("-" * 40 + "\n")
        for feature in features:
            f.write(f"\n{feature}:\n")
            f.write(f"  Unique values: {df[feature].nunique()}\n")
            f.write(f"  Mode: {df[feature].mode().iloc[0]}\n")
            if df[feature].dtype in ['int64', 'float64']:
                f.write(f"  Mean: {df[feature].mean():.2f}\n")
                f.write(f"  Std Dev: {df[feature].std():.2f}\n")
    
    print(f"\n✅ Summary saved to: {summary_file}")

# Generate summary statistics
generate_summary_statistics(df_clean)

# %% [markdown]
# ## 10. Export Processed Data for Modeling

# %%
def export_processed_data(df, filename='processed_behavioral_data.csv'):
    """
    Export the cleaned and processed dataset for modeling
    """
    # Create a copy for export
    df_export = df.copy()
    
    # Add derived features if needed
    df_export['PHYSHLTH_GROUP'] = pd.cut(df_export['PHYSHLTH'], 
                                         bins=[0, 5, 10, 20, 30, 100],
                                         labels=['0-5', '6-10', '11-20', '21-30', '>30/Special'],
                                         include_lowest=True)
    
    # Export to CSV
    df_export.to_csv(filename, index=False)
    
    print(f"✅ Processed data exported to: {filename}")
    print(f"   • Rows: {len(df_export):,}")
    print(f"   • Columns: {len(df_export.columns)}")
    print(f"   • File size: {len(df_export.to_csv(index=False).encode('utf-8')) / 1024:.2f} KB")
    
    return df_export

# Export the data
exported_df = export_processed_data(df_clean)

# %% [markdown]
# ## 11. Recommendations and Next Steps

# %%
print("ANALYSIS RECOMMENDATIONS AND NEXT STEPS")
print("=" * 80)

recommendations = [
    "1. MODEL DEVELOPMENT:",
    "   • Implement machine learning models (Logistic Regression, Random Forest)",
    "   • Use SMOTE or other techniques to handle class imbalance",
    "   • Perform cross-validation to ensure model generalizability",
    
    "\n2. FEATURE ENGINEERING:",
    "   • Create interaction terms between key variables",
    "   • Bin continuous variables for better interpretability",
    "   • Consider adding derived features (e.g., BMI if available)",
    
    "\n3. ADDITIONAL ANALYSES:",
    "   • Cluster analysis to identify distinct risk groups",
    "   • Time-series analysis if longitudinal data available",
    "   • Geospatial analysis by state if location data available",
    
    "\n4. DATA ENHANCEMENT:",
    "   • Merge with additional health indicators if available",
    "   • Consider imputation methods for missing values",
    "   • Validate with external datasets",
    
    "\n5. VISUALIZATION ENHANCEMENTS:",
    "   • Create interactive dashboards with Plotly or Bokeh",
    "   • Develop risk prediction tools",
    "   • Create educational materials based on findings",
]

for rec in recommendations:
    print(rec)

# %% [markdown]
# ## 12. References and Data Sources

# %%
print("REFERENCES AND DATA SOURCES")
print("=" * 80)

references = {
    "CDC BRFSS": "Behavioral Risk Factor Surveillance System, 2015",
    "Data Dictionary": "https://www.cdc.gov/brfss/annual_data/2015/pdf/codebook15_llcp.pdf",
    "Analysis Methods": "CDC BRFSS Analysis Guidance",
    "Related Studies": [
        "Kaiser Permanente - Hypertension Risk Factors",
        "American Heart Association - Behavioral Risk Factors",
        "WHO - Global Hypertension Report"
    ]
}

for key, value in references.items():
    if isinstance(value, list):
        print(f"\n{key}:")
        for item in value:
            print(f"  • {item}")
    else:
        print(f"\n{key}: {value}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE - READY FOR MODELING PHASE")
print("=" * 80)