import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)

STATISTICAL_FEATURES = list(m for m in os.environ["STATISTICAL_FEATURES"].replace("\n", "").split(","))
CLASSIFICATION_TYPE = os.environ["CLASSIFICATION_TYPE"]


def extract_features(df):
    """
    Extract statistical features from the EEG data.

    Parameters:
    - df (np.array): EEG data of shape (1, channels, samples)

    Returns:
    - pd.DataFrame: DataFrame containing the extracted features
    """    
    result = pd.DataFrame(columns=STATISTICAL_FEATURES)
    
    sample_statistic_features = {
        'mean': np.round(df[0, :, :].mean(0), 3),
        'std': np.round(df[0, :, :].std(0), 3),
        'max': np.round(df[0, :, :].max(0), 3),
        'min': np.round(df[0, :, :].min(0), 3),
        'var': np.round(df[0, :, :].var(0), 3)
    }

    r = pd.DataFrame(sample_statistic_features).to_numpy().reshape(-1)
    result = pd.concat([result, pd.DataFrame(r.reshape(-1, len(r)), columns=STATISTICAL_FEATURES)], ignore_index=True)

    return result

def transform_train_data(df_dict, chromosome_features):
    """
    Transform the training data by extracting EEG signals and features.

    Parameters:
    - df_dict (dict): Dictionary containing training data
    - chromosome_features (np.array): Array of selected feature indices

    Returns:
    - tuple: Lists of EEG signals, features, and labels
    """
    X_signal = []
    X_features = []
    y = []

    for key in df_dict.keys():
        for epoch in df_dict[key].eeg_data:
            df_clinical_features = pd.DataFrame(df_dict[key].clinical_features).transpose()
            
            if CLASSIFICATION_TYPE == "Binary":
                clinical_features = df_clinical_features.loc[:, df_clinical_features.columns != 'label'].reset_index(drop=True)
                y.append(df_clinical_features['label'].values[0])
            elif CLASSIFICATION_TYPE == "Category":
                clinical_features = df_clinical_features.loc[:, df_clinical_features.columns != 'Etiology'].reset_index(drop=True)
                y.append(df_clinical_features['Etiology'].values[0])

            epoch_signal = epoch.reshape(1, epoch.shape[1], epoch.shape[0])
            statistical_features = extract_features(epoch_signal)
            features_selected = pd.concat([clinical_features, statistical_features], axis=1)
                                    
            X_signal.append(epoch_signal)
            X_features.append(features_selected[features_selected.columns[chromosome_features]])
               
    return X_signal, X_features, y

def transform_test_data(df_dict, chromosome_features):
    """
    Transform the testing data by extracting EEG signals and features.

    Parameters:
    - df_dict (dict): Dictionary containing testing data
    - chromosome_features (np.array): Array of selected feature indices

    Returns:
    - tuple: Lists of patient EEG signals, features, and labels
    """
    patients_data_signal = []
    patients_data_features = []
    patients_labels = []

    for key in df_dict.keys():
        X_signal = []
        X_features = []
        y = []

        for epoch in df_dict[key].eeg_data:
            df_clinical_features = pd.DataFrame(df_dict[key].clinical_features).transpose()
            
            
            if CLASSIFICATION_TYPE == "Binary":
                clinical_features = df_clinical_features.loc[:, df_clinical_features.columns != 'label'].reset_index(drop=True)
                y.append(df_clinical_features['label'].values[0])
            elif CLASSIFICATION_TYPE == "Category":
                clinical_features = df_clinical_features.loc[:, df_clinical_features.columns != 'Etiology'].reset_index(drop=True)
                y.append(df_clinical_features['Etiology'].values[0])
            
                        
            epoch_signal = epoch.reshape(1, epoch.shape[1], epoch.shape[0])
            statistical_features = extract_features(epoch_signal)
            features_selected = pd.concat([clinical_features, statistical_features], axis=1)

            X_signal.append(epoch_signal)
            X_features.append(features_selected[features_selected.columns[chromosome_features]])
            
        
        patients_data_signal.append(X_signal)
        patients_data_features.append(X_features)
        patients_labels.append(y)

    return patients_data_signal, patients_data_features, patients_labels
