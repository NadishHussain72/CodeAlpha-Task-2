"""
Complete Exploratory Data Analysis (EDA) Tool - All-in-One File
Save this as: eda_tool.py
Run with: python eda_tool.py

Features:
- Automated data profiling
- Statistical analysis
- Visualization generation
- Hypothesis testing
- Anomaly detection
- Pattern identification
- Interactive GUI menu
- Command line interface
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm, ttest_ind, chi2_contingency, f_oneway
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import logging
from datetime import datetime
from collections import Counter
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('eda.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================
# CONFIGURATION
# ============================

class EDAConfig:
    """Configuration for EDA analysis"""
    VISUALIZATION_DPI = 100
    MAX_CATEGORIES = 20  # Max unique values to treat as categorical
    CORRELATION_THRESHOLD = 0.7  # High correlation threshold
    OUTLIER_METHOD = 'iqr'  # 'iqr' or 'zscore'
    NUM_BINS = 30  # Default bins for histograms
    FIGURE_SIZE = (12, 8)
    SAVE_FIGURES = True
    FIGURES_DIR = 'eda_figures'

# Create figures directory
os.makedirs(EDAConfig.FIGURES_DIR, exist_ok=True)

# ============================
# DATA LOADING AND PREPROCESSING
# ============================

class DataLoader:
    """Load data from various sources"""
    
    @staticmethod
    def load_csv(filepath, **kwargs):
        """Load CSV file"""
        try:
            df = pd.read_csv(filepath, **kwargs)
            logger.info(f"Loaded CSV: {filepath} ({len(df)} rows, {len(df.columns)} columns)")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return None
    
    @staticmethod
    def load_excel(filepath, sheet_name=0, **kwargs):
        """Load Excel file"""
        try:
            df = pd.read_excel(filepath, sheet_name=sheet_name, **kwargs)
            logger.info(f"Loaded Excel: {filepath} ({len(df)} rows, {len(df.columns)} columns)")
            return df
        except Exception as e:
            logger.error(f"Error loading Excel: {e}")
            return None
    
    @staticmethod
    def load_json(filepath, **kwargs):
        """Load JSON file"""
        try:
            df = pd.read_json(filepath, **kwargs)
            logger.info(f"Loaded JSON: {filepath} ({len(df)} rows, {len(df.columns)} columns)")
            return df
        except Exception as e:
            logger.error(f"Error loading JSON: {e}")
            return None
    
    @staticmethod
    def load_from_scraper():
        """Load data from web scraper output"""
        try:
            # Check common locations
            scraped_dir = 'scraped_data'
            if os.path.exists(scraped_dir):
                files = [f for f in os.listdir(scraped_dir) if f.endswith(('.csv', '.xlsx', '.json'))]
                if files:
                    print("\nAvailable scraped data files:")
                    for i, f in enumerate(files, 1):
                        print(f"  {i}. {f}")
                    
                    choice = input("Select file number (or 0 to cancel): ").strip()
                    if choice.isdigit() and 0 < int(choice) <= len(files):
                        filepath = os.path.join(scraped_dir, files[int(choice)-1])
                        if filepath.endswith('.csv'):
                            return DataLoader.load_csv(filepath)
                        elif filepath.endswith('.xlsx'):
                            return DataLoader.load_excel(filepath)
                        elif filepath.endswith('.json'):
                            return DataLoader.load_json(filepath)
            return None
        except Exception as e:
            logger.error(f"Error loading from scraper: {e}")
            return None

# ============================
# EDA CORE CLASS
# ============================

class ExploratoryDataAnalysis:
    """Main EDA class with comprehensive analysis capabilities"""
    
    def __init__(self, df=None, name="Dataset"):
        """
        Initialize EDA with dataframe
        
        Args:
            df: pandas DataFrame
            name: Name of the dataset
        """
        self.df = df
        self.name = name
        self.results = {}
        self.figures = []
        
        if df is not None:
            self._initial_analysis()
    
    def _initial_analysis(self):
        """Perform initial data analysis"""
        logger.info(f"Starting EDA for: {self.name}")
        
        # Basic info
        self.results['shape'] = self.df.shape
        self.results['columns'] = list(self.df.columns)
        self.results['dtypes'] = self.df.dtypes.to_dict()
        self.results['missing'] = self.df.isnull().sum().to_dict()
        
        # Data types summary
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = self.df.select_dtypes(include=['datetime64']).columns.tolist()
        
        self.results['numeric_cols'] = numeric_cols
        self.results['categorical_cols'] = categorical_cols
        self.results['datetime_cols'] = datetime_cols
        
        logger.info(f"Found {len(numeric_cols)} numeric, {len(categorical_cols)} categorical, {len(datetime_cols)} datetime columns")
    
    # ============================
    # DATA PROFILING
    # ============================
    
    def profile_dataframe(self):
        """Generate comprehensive dataframe profile"""
        if self.df is None:
            logger.error("No data loaded")
            return None
        
        profile = {
            'dataset_name': self.name,
            'timestamp': datetime.now().isoformat(),
            'basic_info': self._basic_info(),
            'statistics': self._statistical_summary(),
            'missing_values': self._missing_analysis(),
            'duplicates': self._duplicate_analysis(),
            'data_types': self._data_type_analysis(),
            'outliers': self._outlier_analysis(),
            'correlations': self._correlation_analysis(),
            'unusual_patterns': self._detect_patterns()
        }
        
        self.results['profile'] = profile
        return profile
    
    def _basic_info(self):
        """Basic information about the dataset"""
        df = self.df
        return {
            'rows': len(df),
            'columns': len(df.columns),
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
            'complete_rows': len(df.dropna()),
            'complete_columns': len(df.columns) - df.isnull().sum().sum()
        }
    
    def _statistical_summary(self):
        """Statistical summary for numeric and categorical columns"""
        df = self.df
        stats = {}
        
        # Numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats['numeric'] = df[numeric_cols].describe().to_dict()
            
            # Additional statistics
            for col in numeric_cols:
                stats['numeric_extra'] = stats.get('numeric_extra', {})
                stats['numeric_extra'][col] = {
                    'skewness': df[col].skew(),
                    'kurtosis': df[col].kurtosis(),
                    'variance': df[col].var(),
                    'range': df[col].max() - df[col].min(),
                    'iqr': df[col].quantile(0.75) - df[col].quantile(0.25)
                }
        
        # Categorical columns
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            stats['categorical'] = {}
            for col in cat_cols:
                if df[col].nunique() <= EDAConfig.MAX_CATEGORIES:
                    stats['categorical'][col] = {
                        'unique_count': df[col].nunique(),
                        'most_frequent': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                        'frequency': df[col].value_counts().head(10).to_dict()
                    }
        
        return stats
    
    def _missing_analysis(self):
        """Analyze missing values"""
        df = self.df
        missing_stats = {
            'total_missing': df.isnull().sum().sum(),
            'missing_per_column': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'columns_with_missing': [col for col in df.columns if df[col].isnull().sum() > 0]
        }
        
        # Pattern analysis
        if missing_stats['columns_with_missing']:
            # Check if missing values are correlated
            missing_matrix = df.isnull().astype(int)
            if len(missing_matrix.columns) > 1:
                missing_corr = missing_matrix.corr()
                missing_stats['missing_correlation'] = missing_corr.to_dict()
        
        return missing_stats
    
    def _duplicate_analysis(self):
        """Analyze duplicate rows"""
        df = self.df
        return {
            'duplicate_rows': df.duplicated().sum(),
            'duplicate_percentage': (df.duplicated().sum() / len(df) * 100),
            'duplicate_columns': [col for col in df.columns if df[col].duplicated().sum() > 0]
        }
    
    def _data_type_analysis(self):
        """Analyze data types and memory usage"""
        df = self.df
        type_analysis = {
            'dtype_counts': df.dtypes.value_counts().to_dict(),
            'memory_by_type': {},
            'suggested_optimizations': []
        }
        
        # Memory by data type
        for dtype in df.dtypes.unique():
            cols = df.select_dtypes(include=[dtype]).columns
            if len(cols) > 0:
                memory = df[cols].memory_usage(deep=True).sum() / 1024**2
                type_analysis['memory_by_type'][str(dtype)] = memory
        
        # Suggest optimizations
        for col in df.columns:
            if df[col].dtype == 'object':
                unique_ratio = df[col].nunique() / len(df)
                if unique_ratio < 0.5 and df[col].nunique() <= 50:
                    type_analysis['suggested_optimizations'].append(
                        f"Column '{col}' could be converted to category (unique ratio: {unique_ratio:.2f})"
                    )
        
        return type_analysis
    
    def _outlier_analysis(self):
        """Detect outliers in numeric columns"""
        df = self.df
        outlier_results = {}
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            data = df[col].dropna()
            if len(data) == 0:
                continue
            
            if EDAConfig.OUTLIER_METHOD == 'iqr':
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = data[(data < lower_bound) | (data > upper_bound)]
                
                outlier_results[col] = {
                    'method': 'IQR',
                    'count': len(outliers),
                    'percentage': (len(outliers) / len(data) * 100),
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound,
                    'outlier_values': outliers.tolist()[:10]  # First 10 outliers
                }
            
            elif EDAConfig.OUTLIER_METHOD == 'zscore':
                z_scores = np.abs(stats.zscore(data))
                outliers = data[z_scores > 3]
                
                outlier_results[col] = {
                    'method': 'Z-Score',
                    'count': len(outliers),
                    'percentage': (len(outliers) / len(data) * 100),
                    'threshold': 3,
                    'outlier_values': outliers.tolist()[:10]
                }
        
        return outlier_results
    
    def _correlation_analysis(self):
        """Analyze correlations between variables"""
        df = self.df
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return {'message': 'Not enough numeric columns for correlation analysis'}
        
        correlation_matrix = df[numeric_cols].corr()
        
        # Find high correlations
        high_corr = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > EDAConfig.CORRELATION_THRESHOLD:
                    high_corr.append({
                        'col1': correlation_matrix.columns[i],
                        'col2': correlation_matrix.columns[j],
                        'correlation': corr_value
                    })
        
        return {
            'matrix': correlation_matrix.to_dict(),
            'high_correlations': high_corr,
            'num_high_correlations': len(high_corr)
        }
    
    def _detect_patterns(self):
        """Detect unusual patterns in the data"""
        df = self.df
        patterns = []
        
        # Check for constant columns
        for col in df.columns:
            if df[col].nunique() == 1:
                patterns.append({
                    'type': 'constant_column',
                    'column': col,
                    'description': f"Column '{col}' has only one unique value: {df[col].iloc[0]}"
                })
        
        # Check for almost constant columns
        for col in df.columns:
            if df[col].nunique() <= 2 and df[col].nunique() > 1:
                value_counts = df[col].value_counts()
                if (value_counts.iloc[0] / len(df)) > 0.95:
                    patterns.append({
                        'type': 'imbalanced_column',
                        'column': col,
                        'description': f"Column '{col}' is highly imbalanced: {value_counts.iloc[0]} out of {len(df)} rows have same value"
                    })
        
        # Check for duplicate column names (prefixes)
        for i, col1 in enumerate(df.columns):
            for col2 in df.columns[i+1:]:
                if col1 in col2 or col2 in col1:
                    patterns.append({
                        'type': 'similar_column_names',
                        'columns': [col1, col2],
                        'description': f"Columns '{col1}' and '{col2}' have similar names"
                    })
        
        return patterns
    
    # ============================
    # VISUALIZATION
    # ============================
    
    def create_visualizations(self, save=True):
        """Generate comprehensive visualizations"""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        print("\nGenerating visualizations...")
        figures = []
        
        # 1. Distribution plots for numeric columns
        figures.extend(self._plot_distributions(save))
        
        # 2. Categorical analysis
        figures.extend(self._plot_categorical(save))
        
        # 3. Correlation heatmap
        figures.extend(self._plot_correlations(save))
        
        # 4. Box plots for outliers
        figures.extend(self._plot_outliers(save))
        
        # 5. Missing values heatmap
        figures.extend(self._plot_missing(save))
        
        # 6. Pair plots for relationships
        figures.extend(self._plot_pairwise(save))
        
        # 7. Time series if datetime columns exist
        figures.extend(self._plot_timeseries(save))
        
        self.figures = figures
        print(f"✓ Generated {len(figures)} visualizations")
        
        return figures
    
    def _plot_distributions(self, save=True):
        """Plot distributions for numeric columns"""
        figures = []
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return figures
        
        # Individual histograms
        for col in numeric_cols:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Histogram with KDE
            self.df[col].hist(bins=EDAConfig.NUM_BINS, ax=axes[0], edgecolor='black', alpha=0.7)
            axes[0].set_title(f'Distribution of {col}')
            axes[0].set_xlabel(col)
            axes[0].set_ylabel('Frequency')
            
            # Box plot
            self.df.boxplot(column=col, ax=axes[1])
            axes[1].set_title(f'Box Plot of {col}')
            
            plt.tight_layout()
            
            if save:
                filename = f"{EDAConfig.FIGURES_DIR}/distribution_{col}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
                logger.info(f"Saved: {filename}")
            
            figures.append(fig)
        
        # Combined histogram grid
        if len(numeric_cols) > 1:
            n_cols = min(4, len(numeric_cols))
            n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*3))
            axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
            
            for i, col in enumerate(numeric_cols):
                if i < len(axes):
                    self.df[col].hist(bins=EDAConfig.NUM_BINS, ax=axes[i], edgecolor='black', alpha=0.7)
                    axes[i].set_title(col)
                    axes[i].set_xlabel('Value')
                    axes[i].set_ylabel('Frequency')
            
            # Hide unused subplots
            for i in range(len(numeric_cols), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            
            if save:
                filename = f"{EDAConfig.FIGURES_DIR}/distributions_grid_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
                logger.info(f"Saved: {filename}")
            
            figures.append(fig)
        
        return figures
    
    def _plot_categorical(self, save=True):
        """Plot categorical variables"""
        figures = []
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        
        # Filter categorical columns with reasonable number of categories
        cat_cols = [col for col in cat_cols if self.df[col].nunique() <= EDAConfig.MAX_CATEGORIES]
        
        if len(cat_cols) == 0:
            return figures
        
        n_cols = min(3, len(cat_cols))
        n_rows = (len(cat_cols) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*5, n_rows*4))
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
        
        for i, col in enumerate(cat_cols):
            if i < len(axes):
                value_counts = self.df[col].value_counts().head(10)
                value_counts.plot(kind='bar', ax=axes[i], color='skyblue', edgecolor='black')
                axes[i].set_title(f'{col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Count')
                axes[i].tick_params(axis='x', rotation=45)
        
        # Hide unused subplots
        for i in range(len(cat_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save:
            filename = f"{EDAConfig.FIGURES_DIR}/categorical_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
            logger.info(f"Saved: {filename}")
        
        figures.append(fig)
        return figures
    
    def _plot_correlations(self, save=True):
        """Plot correlation heatmap"""
        figures = []
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return figures
        
        correlation_matrix = self.df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=EDAConfig.FIGURE_SIZE)
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='RdBu_r', center=0, linewidths=0.5, ax=ax)
        ax.set_title('Correlation Matrix')
        
        plt.tight_layout()
        
        if save:
            filename = f"{EDAConfig.FIGURES_DIR}/correlation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
            logger.info(f"Saved: {filename}")
        
        figures.append(fig)
        return figures
    
    def _plot_outliers(self, save=True):
        """Plot box plots for outlier detection"""
        figures = []
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return figures
        
        # Box plots for all numeric columns
        fig, ax = plt.subplots(figsize=EDAConfig.FIGURE_SIZE)
        self.df[numeric_cols].boxplot(ax=ax, rot=45)
        ax.set_title('Box Plots for Outlier Detection')
        
        plt.tight_layout()
        
        if save:
            filename = f"{EDAConfig.FIGURES_DIR}/outliers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
            logger.info(f"Saved: {filename}")
        
        figures.append(fig)
        return figures
    
    def _plot_missing(self, save=True):
        """Plot missing values heatmap"""
        figures = []
        
        if self.df.isnull().sum().sum() == 0:
            return figures
        
        fig, ax = plt.subplots(figsize=EDAConfig.FIGURE_SIZE)
        missing_matrix = self.df.isnull()
        sns.heatmap(missing_matrix, cbar=True, yticklabels=False, cmap='viridis', ax=ax)
        ax.set_title('Missing Values Heatmap')
        ax.set_xlabel('Columns')
        ax.set_ylabel('Rows')
        
        plt.tight_layout()
        
        if save:
            filename = f"{EDAConfig.FIGURES_DIR}/missing_values_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
            logger.info(f"Saved: {filename}")
        
        figures.append(fig)
        return figures
    
    def _plot_pairwise(self, save=True):
        """Plot pairwise relationships"""
        figures = []
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2 or len(numeric_cols) > 10:
            return figures
        
        try:
            # Pair plot for a subset of columns
            if len(numeric_cols) > 6:
                cols_to_plot = numeric_cols[:6]
            else:
                cols_to_plot = numeric_cols
            
            fig = sns.pairplot(self.df[cols_to_plot], diag_kind='kde', 
                              plot_kws={'alpha': 0.6}, diag_kws={'fill': True})
            fig.fig.suptitle('Pairwise Relationships', y=1.02)
            
            if save:
                filename = f"{EDAConfig.FIGURES_DIR}/pairwise_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
                logger.info(f"Saved: {filename}")
            
            figures.append(fig.fig)
        except Exception as e:
            logger.error(f"Error creating pair plot: {e}")
        
        return figures
    
    def _plot_timeseries(self, save=True):
        """Plot time series data if datetime columns exist"""
        figures = []
        datetime_cols = self.df.select_dtypes(include=['datetime64']).columns
        
        if len(datetime_cols) == 0:
            return figures
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return figures
        
        for date_col in datetime_cols:
            # Try to group by date and plot numeric columns
            try:
                df_grouped = self.df.groupby(date_col)[numeric_cols].mean()
                
                if len(numeric_cols) > 0:
                    fig, ax = plt.subplots(figsize=EDAConfig.FIGURE_SIZE)
                    df_grouped.plot(ax=ax, marker='o', linestyle='-', alpha=0.7)
                    ax.set_title(f'Time Series Analysis by {date_col}')
                    ax.set_xlabel(date_col)
                    ax.set_ylabel('Value')
                    ax.legend(loc='best')
                    ax.grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    
                    if save:
                        filename = f"{EDAConfig.FIGURES_DIR}/timeseries_{date_col}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                        plt.savefig(filename, dpi=EDAConfig.VISUALIZATION_DPI, bbox_inches='tight')
                        logger.info(f"Saved: {filename}")
                    
                    figures.append(fig)
            except Exception as e:
                logger.error(f"Error plotting time series for {date_col}: {e}")
        
        return figures
    
    # ============================
    # HYPOTHESIS TESTING
    # ============================
    
    def hypothesis_testing(self):
        """Perform statistical hypothesis tests"""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        print("\nPerforming hypothesis tests...")
        results = {}
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        
        # 1. Test normality (Shapiro-Wilk) for numeric columns
        if len(numeric_cols) > 0:
            results['normality'] = {}
            for col in numeric_cols[:10]:  # Limit to first 10 columns
                data = self.df[col].dropna()
                if len(data) > 3 and len(data) < 5000:
                    try:
                        stat, p_value = stats.shapiro(data)
                        results['normality'][col] = {
                            'statistic': stat,
                            'p_value': p_value,
                            'is_normal': p_value > 0.05
                        }
                    except Exception as e:
                        logger.error(f"Error testing normality for {col}: {e}")
        
        # 2. Test relationships between numeric and categorical
        if len(numeric_cols) > 0 and len(cat_cols) > 0:
            results['group_comparisons'] = {}
            for num_col in numeric_cols[:5]:  # Limit to first 5 numeric columns
                for cat_col in cat_cols[:3]:  # Limit to first 3 categorical columns
                    if self.df[cat_col].nunique() <= 10 and self.df[cat_col].nunique() > 1:
                        try:
                            groups = [group.dropna() for name, group in self.df.groupby(cat_col)[num_col]]
                            groups = [g for g in groups if len(g) > 0]
                            
                            if len(groups) >= 2:
                                # ANOVA test
                                f_stat, p_value = f_oneway(*groups)
                                results['group_comparisons'][f"{num_col}_vs_{cat_col}"] = {
                                    'test': 'ANOVA',
                                    'f_statistic': f_stat,
                                    'p_value': p_value,
                                    'significant': p_value < 0.05
                                }
                        except Exception as e:
                            logger.error(f"Error testing {num_col} vs {cat_col}: {e}")
        
        # 3. Chi-square test for categorical variables
        if len(cat_cols) >= 2:
            results['chi_square'] = {}
            for i, col1 in enumerate(cat_cols):
                for col2 in cat_cols[i+1:]:
                    if (self.df[col1].nunique() <= 10 and self.df[col2].nunique() <= 10):
                        try:
                            contingency_table = pd.crosstab(self.df[col1], self.df[col2])
                            chi2, p_value, dof, expected = chi2_contingency(contingency_table)
                            results['chi_square'][f"{col1}_vs_{col2}"] = {
                                'chi2': chi2,
                                'p_value': p_value,
                                'degrees_of_freedom': dof,
                                'significant': p_value < 0.05
                            }
                        except Exception as e:
                            logger.error(f"Error in chi-square test for {col1} vs {col2}: {e}")
        
        self.results['hypothesis_tests'] = results
        return results
    
    # ============================
    # ADVANCED ANALYSIS
    # ============================
    
    def advanced_analysis(self):
        """Perform advanced statistical analysis"""
        if self.df is None:
            logger.error("No data loaded")
            return
        
        print("\nPerforming advanced analysis...")
        results = {}
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        # PCA for dimensionality reduction
        if len(numeric_cols) >= 3:
            try:
                scaler = StandardScaler()
                scaled_data = scaler.fit_transform(self.df[numeric_cols].fillna(0))
                
                pca = PCA()
                pca_result = pca.fit_transform(scaled_data)
                
                results['pca'] = {
                    'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
                    'cumulative_variance': np.cumsum(pca.explained_variance_ratio_).tolist(),
                    'components': pca.components_.tolist(),
                    'num_components': len(numeric_cols)
                }
            except Exception as e:
                logger.error(f"Error in PCA analysis: {e}")
        
        self.results['advanced_analysis'] = results
        return results
    
    # ============================
    # REPORT GENERATION
    # ============================
    
    def generate_report(self, format='json'):
        """Generate comprehensive EDA report"""
        if self.df is None:
            logger.error("No data loaded")
            return None
        
        print("\nGenerating EDA report...")
        
        # Collect all analysis
        profile = self.profile_dataframe()
        hypothesis = self.hypothesis_testing()
        advanced = self.advanced_analysis()
        
        report = {
            'metadata': {
                'dataset_name': self.name,
                'timestamp': datetime.now().isoformat(),
                'analysis_version': '1.0'
            },
            'data_profile': profile,
            'hypothesis_tests': hypothesis,
            'advanced_analysis': advanced,
            'visualizations': {
                'count': len(self.figures),
                'directory': EDAConfig.FIGURES_DIR
            }
        }
        
        # Save report
        if format == 'json':
            filename = f"eda_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            logger.info(f"Report saved to {filename}")
        
        elif format == 'text':
            filename = f"eda_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(filename, 'w') as f:
                f.write(f"EDA Report for: {self.name}\n")
                f.write("="*60 + "\n\n")
                f.write(str(profile) + "\n\n")
                f.write(str(hypothesis) + "\n\n")
                f.write(str(advanced) + "\n\n")
            logger.info(f"Report saved to {filename}")
        
        self.results['report'] = report
        return report
    
    # ============================
    # DATA QUALITY CHECKS
    # ============================
    
    def data_quality_report(self):
        """Generate data quality assessment report"""
        if self.df is None:
            logger.error("No data loaded")
            return None
        
        print("\nChecking data quality...")
        
        quality_report = {
            'issues': [],
            'warnings': [],
            'suggestions': []
        }
        
        # Check for missing values
        for col in self.df.columns:
            missing_pct = (self.df[col].isnull().sum() / len(self.df)) * 100
            if missing_pct > 50:
                quality_report['issues'].append(
                    f"Column '{col}' has {missing_pct:.1f}% missing values - consider dropping"
                )
            elif missing_pct > 20:
                quality_report['warnings'].append(
                    f"Column '{col}' has {missing_pct:.1f}% missing values - consider imputation"
                )
        
        # Check for duplicates
        dup_count = self.df.duplicated().sum()
        if dup_count > 0:
            dup_pct = (dup_count / len(self.df)) * 100
            if dup_pct > 10:
                quality_report['issues'].append(
                    f"Found {dup_count} duplicate rows ({dup_pct:.1f}%) - consider removing"
                )
            else:
                quality_report['warnings'].append(
                    f"Found {dup_count} duplicate rows ({dup_pct:.1f}%)"
                )
        
        # Check for constant columns
        for col in self.df.columns:
            if self.df[col].nunique() == 1:
                quality_report['issues'].append(
                    f"Column '{col}' is constant - consider dropping"
                )
        
        # Check for outliers
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = self.df[(self.df[col] < lower) | (self.df[col] > upper)][col]
            
            if len(outliers) > 0:
                outlier_pct = (len(outliers) / len(self.df)) * 100
                if outlier_pct > 10:
                    quality_report['issues'].append(
                        f"Column '{col}' has {len(outliers)} outliers ({outlier_pct:.1f}%) - investigate"
                    )
                else:
                    quality_report['warnings'].append(
                        f"Column '{col}' has {len(outliers)} outliers ({outlier_pct:.1f}%)"
                    )
        
        # Check for high cardinality
        for col in self.df.select_dtypes(include=['object']).columns:
            unique_count = self.df[col].nunique()
            if unique_count > 100:
                quality_report['warnings'].append(
                    f"Column '{col}' has high cardinality ({unique_count} unique values)"
                )
        
        # Add suggestions
        if quality_report['issues'] or quality_report['warnings']:
            quality_report['suggestions'] = [
                "1. Handle missing values: imputation or deletion",
                "2. Remove or investigate duplicate rows",
                "3. Consider outlier treatment: capping or transformation",
                "4. Convert high-cardinality columns to appropriate types",
                "5. Consider feature engineering based on domain knowledge"
            ]
        else:
            quality_report['suggestions'] = ["Data quality looks good! No major issues found."]
        
        return quality_report

# ============================
# MAIN APPLICATION
# ============================

class EDAApp:
    """Main EDA application with interactive menu"""
    
    def __init__(self):
        self.df = None
        self.eda = None
        self.name = "Dataset"
    
    def print_menu(self):
        """Print main menu"""
        print("\n" + "="*60)
        print("   EXPLORATORY DATA ANALYSIS (EDA) TOOL")
        print("="*60)
        print("1. Load Data")
        print("2. View Data Summary")
        print("3. Run Comprehensive EDA")
        print("4. Generate Visualizations")
        print("5. Hypothesis Testing")
        print("6. Data Quality Report")
        print("7. Generate Full Report")
        print("8. Export Results")
        print("9. Load Data from Web Scraper")
        print("10. Help & Documentation")
        print("0. Exit")
        print("="*60)
        return input("Select option: ").strip()
    
    def run(self):
        """Run the application"""
        print("\n" + "="*60)
        print("  WELCOME TO EXPLORATORY DATA ANALYSIS TOOL")
        print("="*60)
        
        while True:
            choice = self.print_menu()
            
            if choice == '0':
                self._exit_app()
                break
            elif choice == '1':
                self._load_data()
            elif choice == '2':
                self._view_summary()
            elif choice == '3':
                self._run_eda()
            elif choice == '4':
                self._generate_visualizations()
            elif choice == '5':
                self._hypothesis_testing()
            elif choice == '6':
                self._quality_report()
            elif choice == '7':
                self._generate_report()
            elif choice == '8':
                self._export_results()
            elif choice == '9':
                self._load_from_scraper()
            elif choice == '10':
                self._show_help()
            else:
                print("Invalid option. Please try again.")
    
    def _load_data(self):
        """Load data from file"""
        print("\n--- LOAD DATA ---")
        print("1. CSV")
        print("2. Excel")
        print("3. JSON")
        print("4. Back to menu")
        
        choice = input("Select file type: ").strip()
        
        if choice == '4':
            return
        
        filepath = input("Enter file path: ").strip()
        if not os.path.exists(filepath):
            print(f"Error: File not found: {filepath}")
            return
        
        loader = DataLoader()
        
        if choice == '1':
            self.df = loader.load_csv(filepath)
        elif choice == '2':
            self.df = loader.load_excel(filepath)
        elif choice == '3':
            self.df = loader.load_json(filepath)
        else:
            print("Invalid choice")
            return
        
        if self.df is not None:
            self.name = os.path.basename(filepath)
            self.eda = ExploratoryDataAnalysis(self.df, self.name)
            print(f"\n✓ Loaded dataset: {self.name}")
            print(f"  Shape: {self.df.shape}")
            print(f"  Columns: {list(self.df.columns)}")
    
    def _load_from_scraper(self):
        """Load data from web scraper output"""
        print("\n--- LOAD FROM WEB SCRAPER ---")
        df = DataLoader.load_from_scraper()
        
        if df is not None:
            self.df = df
            self.name = "Scraped Data"
            self.eda = ExploratoryDataAnalysis(self.df, self.name)
            print(f"\n✓ Loaded dataset from web scraper")
            print(f"  Shape: {self.df.shape}")
    
    def _view_summary(self):
        """View data summary"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- DATA SUMMARY ---")
        print(f"Dataset: {self.name}")
        print(f"Rows: {len(self.df)}")
        print(f"Columns: {len(self.df.columns)}")
        print(f"\nColumns and Data Types:")
        for col in self.df.columns:
            print(f"  {col}: {self.df[col].dtype} ({self.df[col].nunique()} unique)")
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\nData Types Summary:")
        print(self.df.dtypes.value_counts())
        
        print("\nMissing Values:")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found")
    
    def _run_eda(self):
        """Run comprehensive EDA"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- RUNNING COMPREHENSIVE EDA ---")
        print("This may take a few moments...")
        
        try:
            # Generate visualizations first
            self.eda.create_visualizations(save=True)
            
            # Run all analyses
            self.eda.profile_dataframe()
            self.eda.hypothesis_testing()
            self.eda.advanced_analysis()
            
            print("\n✓ EDA completed successfully!")
            print(f"  Visualizations saved to: {EDAConfig.FIGURES_DIR}/")
            
            # Show key findings
            profile = self.eda.results.get('profile', {})
            if profile:
                print("\nKey Findings:")
                print(f"  - Total rows: {profile['basic_info']['rows']}")
                print(f"  - Total columns: {profile['basic_info']['columns']}")
                print(f"  - Numeric columns: {len(profile['statistics'].get('numeric', {}))}")
                print(f"  - Categorical columns: {len(profile['statistics'].get('categorical', {}))}")
                
                missing = profile.get('missing_values', {})
                if missing.get('total_missing', 0) > 0:
                    print(f"  - Missing values: {missing['total_missing']}")
                
                outliers = profile.get('outliers', {})
                if outliers:
                    outlier_cols = [col for col, data in outliers.items() if data.get('count', 0) > 0]
                    if outlier_cols:
                        print(f"  - Columns with outliers: {', '.join(outlier_cols[:5])}")
        
        except Exception as e:
            logger.error(f"Error in EDA: {e}")
            print(f"Error: {e}")
    
    def _generate_visualizations(self):
        """Generate only visualizations"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- GENERATING VISUALIZATIONS ---")
        self.eda.create_visualizations(save=True)
        print(f"✓ Visualizations saved to: {EDAConfig.FIGURES_DIR}/")
    
    def _hypothesis_testing(self):
        """Run hypothesis tests"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- HYPOTHESIS TESTING ---")
        results = self.eda.hypothesis_testing()
        
        if results:
            print("\nHypothesis Test Results:")
            
            # Normality tests
            if 'normality' in results:
                print("\nNormality Tests (Shapiro-Wilk):")
                for col, data in results['normality'].items():
                    status = "✓ Normal" if data['is_normal'] else "✗ Not Normal"
                    print(f"  {col}: {status} (p={data['p_value']:.4f})")
            
            # Group comparisons
            if 'group_comparisons' in results:
                print("\nGroup Comparisons (ANOVA):")
                for test, data in results['group_comparisons'].items():
                    status = "✓ Significant" if data['significant'] else "✗ Not Significant"
                    print(f"  {test}: {status} (p={data['p_value']:.4f})")
            
            # Chi-square tests
            if 'chi_square' in results:
                print("\nChi-Square Tests:")
                for test, data in results['chi_square'].items():
                    status = "✓ Significant" if data['significant'] else "✗ Not Significant"
                    print(f"  {test}: {status} (p={data['p_value']:.4f})")
        else:
            print("No hypothesis tests performed (insufficient data)")
    
    def _quality_report(self):
        """Generate data quality report"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- DATA QUALITY REPORT ---")
        report = self.eda.data_quality_report()
        
        if report:
            print("\n" + "="*50)
            print("  DATA QUALITY ASSESSMENT")
            print("="*50)
            
            if report['issues']:
                print("\n🔴 ISSUES FOUND:")
                for issue in report['issues']:
                    print(f"  • {issue}")
            else:
                print("\n✅ No critical issues found")
            
            if report['warnings']:
                print("\n⚠️ WARNINGS:")
                for warning in report['warnings']:
                    print(f"  • {warning}")
            
            if report['suggestions']:
                print("\n💡 SUGGESTIONS:")
                for suggestion in report['suggestions']:
                    print(f"  • {suggestion}")
    
    def _generate_report(self):
        """Generate full EDA report"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- GENERATING FULL REPORT ---")
        
        format_choice = input("Report format (json/text): ").strip().lower()
        if format_choice not in ['json', 'text']:
            format_choice = 'json'
        
        report = self.eda.generate_report(format=format_choice)
        
        if report:
            print(f"\n✓ Report generated successfully!")
            print(f"  Format: {format_choice}")
            print(f"  Visualizations: {len(self.eda.figures)}")
    
    def _export_results(self):
        """Export analysis results"""
        if self.df is None:
            print("[!] No data loaded. Load data first.")
            return
        
        print("\n--- EXPORT RESULTS ---")
        
        # Export cleaned data
        print("Export cleaned data:")
        print("1. CSV")
        print("2. Excel")
        print("3. Back")
        
        choice = input("Select format: ").strip()
        
        if choice == '1':
            filename = f"cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            self.df.to_csv(filename, index=False)
            print(f"✓ Data exported to {filename}")
        elif choice == '2':
            filename = f"cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            self.df.to_excel(filename, index=False)
            print(f"✓ Data exported to {filename}")
    
    def _show_help(self):
        """Show help and documentation"""
        print("\n" + "="*60)
        print("  EDA TOOL - HELP & DOCUMENTATION")
        print("="*60)
        print("""
📊 EXPLORATORY DATA ANALYSIS FEATURES:

1. Data Profiling:
   - Automatic data type detection
   - Statistical summaries (mean, median, std, etc.)
   - Missing value analysis
   - Duplicate detection

2. Visualization:
   - Distribution histograms
   - Box plots for outliers
   - Correlation heatmaps
   - Pair plots for relationships
   - Time series plots
   - Categorical bar charts

3. Hypothesis Testing:
   - Normality tests (Shapiro-Wilk)
   - ANOVA for group comparisons
   - Chi-square tests for categorical variables
   - Correlation analysis

4. Advanced Analysis:
   - PCA for dimensionality reduction
   - Outlier detection (IQR/Z-score)
   - Pattern detection
   - Data quality assessment

5. Export Options:
   - JSON reports
   - Text reports
   - Cleaned data export (CSV/Excel)

📌 QUICK TIPS:
  - Always start with data profiling
  - Check for missing values and outliers
  - Use visualizations to understand distributions
  - Test hypotheses to validate assumptions
  - Document findings in a report

📂 OUTPUT FILES:
  - eda_figures/ : All generated visualizations
  - eda_report_*.json : JSON report
  - eda_report_*.txt : Text report
  - cleaned_data_*.csv : Cleaned data export
  - eda.log : Log file

⚠️ NOTES:
  - Large datasets may take time to process
  - Some visualizations are limited to reduce load
  - PCA requires at least 3 numeric columns
""")
        input("\nPress Enter to return to menu...")
    
    def _exit_app(self):
        """Exit the application"""
        print("\nExiting EDA Tool...")
        print("Goodbye!")
        sys.exit(0)

# ============================
# COMMAND LINE INTERFACE
# ============================

def cli_mode():
    """Command line mode for script usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='EDA Tool')
    parser.add_argument('--file', help='Data file path')
    parser.add_argument('--type', choices=['csv', 'excel', 'json'], default='csv', help='File type')
    parser.add_argument('--output', help='Output report file')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--hypothesis', action='store_true', help='Run hypothesis tests')
    parser.add_argument('--quality', action='store_true', help='Run quality checks')
    parser.add_argument('--full', action='store_true', help='Run full EDA')
    
    args = parser.parse_args()
    
    if not args.file:
        print("Error: --file required")
        return
    
    # Load data
    loader = DataLoader()
    if args.type == 'csv':
        df = loader.load_csv(args.file)
    elif args.type == 'excel':
        df = loader.load_excel(args.file)
    else:
        df = loader.load_json(args.file)
    
    if df is None:
        print("Failed to load data")
        return
    
    # Initialize EDA
    eda = ExploratoryDataAnalysis(df, os.path.basename(args.file))
    
    # Run selected analyses
    if args.full or args.visualize:
        eda.create_visualizations(save=True)
    
    if args.full or args.hypothesis:
        eda.hypothesis_testing()
    
    if args.full or args.quality:
        quality_report = eda.data_quality_report()
        if quality_report:
            print("\nData Quality Report:")
            if quality_report['issues']:
                print("Issues:", quality_report['issues'])
            if quality_report['warnings']:
                print("Warnings:", quality_report['warnings'])
    
    if args.full:
        eda.profile_dataframe()
        eda.advanced_analysis()
    
    # Generate report
    if args.output or args.full:
        eda.generate_report(format='json' if args.output else 'json')
        print(f"Report generated")

# ============================
# ENTRY POINT
# ============================

def main():
    """Main entry point"""
    if len(sys.argv) > 1:
        cli_mode()
    else:
        # Interactive mode
        app = EDAApp()
        try:
            app.run()
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Exiting...")
            sys.exit(0)
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            print(f"Error: {e}")
            sys.exit(1)

if __name__ == "__main__":
    main()