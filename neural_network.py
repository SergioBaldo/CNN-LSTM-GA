from dotenv import load_dotenv, find_dotenv
import tensorflow as tf
import numpy as np
import gc
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils import shuffle
from category_encoders import OneHotEncoder
from statistics import mode
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from src.callback import MyCallback
from src.database import transform_train_data, transform_test_data
import os 
from tensorflow.keras.utils import plot_model

load_dotenv(find_dotenv(), override=True)

PARAMETERS_NAMES = np.array(list(m for m in os.environ["PARAMETERS_NAMES"].replace("\n", "").split(",")))
NUMERO_CANAIS_EEG = int(os.environ["NUMERO_CANAIS_EEG"])
CLASSIFICATION_TYPE = os.environ["CLASSIFICATION_TYPE"]

class Model:
    def __init__(self, df_train, df_test, chromosome_features, chromosome_parameters):
        """
        Initialize the Model class with training and testing datasets, 
        chromosome features, and chromosome parameters.

        Parameters:
        - df_train (pd.DataFrame): Training dataset.
        - df_test (pd.DataFrame): Testing dataset.
        - chromosome_features (np.array): Array indicating the features to use.
        - chromosome_parameters (np.array): Array of hyperparameters for the model.
        """
        self.df_train = df_train
        self.df_test = df_test
        self.chromosome_features = chromosome_features
        self.chromosome_parameters = chromosome_parameters

    def build_model(self, chromosome_features, hyperparameter):
        """
        Build the neural network model based on the given chromosome features and hyperparameters.

        Parameters:
        - chromosome_features (np.array): Array indicating the features to use.
        - hyperparameter (dict): Dictionary of hyperparameters.

        Returns:
        - model (tf.keras.Model): Compiled Keras model.
        """
        # Define the model
        model_1 = tf.keras.models.Sequential(name='model_1')
        model_1.add(tf.keras.layers.Input(shape=[None, NUMERO_CANAIS_EEG], name='deep_input'))

        model_2 = tf.keras.models.Sequential(name='model_2')
        model_2.add(tf.keras.layers.Input(shape=[chromosome_features.sum()], name='wide_input'))

        layer = 1
        flatten = True
        for key, value in hyperparameter.items():
            if key.split('.')[0] == 'filters' and value != '0':
                model_1.add(tf.keras.layers.Conv1D(
                    filters=int(value), 
                    kernel_size=int(hyperparameter[f'kernel_size.{layer}']),
                    padding=hyperparameter[f'padding.{layer}'],
                    activation=hyperparameter['activation_cnn']
                ))
            elif key.split('.')[0] == 'pool_size' and value != '0':
                model_1.add(tf.keras.layers.MaxPooling1D(
                    pool_size=int(hyperparameter[f'pool_size.{layer}']), padding='same'
                ))
            elif key.split('.')[0] == 'dropout':
                if value != '0.0':
                    if flatten:
                        model_1.add(tf.keras.layers.Dropout(float(hyperparameter[f'dropout.{layer}'])))
                    else:
                        out = tf.keras.layers.Dropout(float(hyperparameter[f'dropout.{layer}']))(out)
                layer += 1
            elif key.split('.')[0] == 'lstm_units' and value != '0':
                model_1.add(tf.keras.layers.LSTM(
                    units=int(hyperparameter[f'lstm_units.{layer}']), return_sequences=True
                ))
            elif key.split('.')[0] == 'dense_units':
                if flatten:
                    model_1.add(tf.keras.layers.GlobalAveragePooling1D())
                    
                    input_1 = tf.keras.Input(shape=(None, NUMERO_CANAIS_EEG), name='input_1')
                    input_2 = tf.keras.Input(shape=(chromosome_features.sum(),), name='input_2')
                    model_1(input_1)
                    model_2(input_2)

                    out = tf.keras.layers.concatenate([model_1.output, model_2.output])
                    flatten = False
                if value != '0':
                    out = tf.keras.layers.Dense(
                        units=int(hyperparameter[f'dense_units.{layer}']),
                        activation=hyperparameter['activation_dense']
                    )(out)
                    

        if CLASSIFICATION_TYPE == "Binary":
            out = tf.keras.layers.Dense(units=1, activation='sigmoid')(out)
        elif CLASSIFICATION_TYPE == "Category":
            out = tf.keras.layers.Dense(units=4, activation='softmax')(out)
            
        model = tf.keras.models.Model(inputs=[model_1.input, model_2.input], outputs=[out])
        
        if hyperparameter['optimizer'] == 'sgd':
            optimizer_ = tf.keras.optimizers.SGD(
                learning_rate=float(hyperparameter['learning_rate']),
                momentum=float(hyperparameter['momentum'])
            )
        else:
            optimizer_ = tf.keras.optimizers.Adam(
                learning_rate=float(hyperparameter['learning_rate'])
            )

        if CLASSIFICATION_TYPE == "Binary":
            model.compile(
                loss=tf.keras.losses.binary_crossentropy,
                optimizer=optimizer_,
                metrics=[tf.keras.metrics.BinaryAccuracy(name='accuracy')]
            )        
        elif CLASSIFICATION_TYPE == "Category":            
            model.compile(
                loss=tf.keras.losses.CategoricalCrossentropy(name='categorical_crossentropy'),
                optimizer=optimizer_,
                metrics=[tf.keras.metrics.CategoricalAccuracy(name='categorical_accuracy')]
            )

        return model

    def reset_tensorflow_keras_backend(self):
        """
        Reset the TensorFlow and Keras backend to clear session and free memory.
        """
        tf.keras.backend.clear_session()
        tf.compat.v1.reset_default_graph()
        gc.collect()
        
    def data_with_features_generator(self, X_signal, X_features, y):
        """
        Generator to yield batches of data with both signal and feature inputs.

        Parameters:
        - X_signal (np.array): Signal data.
        - X_features (np.array): Feature data.
        - y (np.array): Labels.

        Yields:
        - tuple: A tuple of inputs and labels.
        """
        
        if CLASSIFICATION_TYPE == "Binary":            
            while True:
                for i in range(len(X_signal)):
                    yield ((tf.convert_to_tensor(X_signal[i]), tf.convert_to_tensor(np.array(X_features[i]).reshape(1, -1))), np.array(y[i]).reshape((-1, 1)))
        elif CLASSIFICATION_TYPE == "Category":
            while True:
                for i in range(len(X_signal)):
                    yield ((tf.convert_to_tensor(X_signal[i]), tf.convert_to_tensor(np.array(X_features[i]).reshape(1, -1))), np.array(y[i]).reshape((1, 4)))

    def metrics(self, y_true, y_pred):
        """
        Calculate and print various evaluation metrics.

        Parameters:
        - y_true (np.array): True labels.
        - y_pred (np.array): Predicted labels.

        Returns:
        - tuple: Accuracy, F1 score (macro), F1 score (weighted), precision, recall.
        """
        acc = round(accuracy_score(y_true, y_pred), 3)
        f1_macro = round(f1_score(y_true, y_pred, average='macro'), 3)
        f1_weighted = round(f1_score(y_true, y_pred, average='weighted'), 3)
        precision = round(precision_score(y_true, y_pred, average='macro', zero_division=0), 3)
        recall = round(recall_score(y_true, y_pred, average='macro', zero_division=0), 3)

        print(f'Accuracy: {acc}')
        print(f'F1 score (macro): {f1_macro}')
        print(f'F1 score (weighted): {f1_weighted}')
        print(f'Precision: {precision}')
        print(f'Recall: {recall}')

        return acc, f1_macro, f1_weighted, precision, recall
    
    def fit_predict(self):
        """
        Fit the model to the training data and predict on the test data.

        Returns:
        - float: The weighted F1 score of the model on the test data.
        """
        gc.collect()

        hyperparameter = dict(zip(PARAMETERS_NAMES, self.chromosome_parameters))

        scaler_features = StandardScaler() if hyperparameter['scaler'] == 'standard' else MinMaxScaler()

        X_train_signal, X_train_features, y_train = transform_train_data(self.df_train, self.chromosome_features)
        X_train_signal, X_train_features, y_train = shuffle(X_train_signal, X_train_features, y_train, random_state=42)
        X_test_signal, X_test_features, y_test = transform_test_data(self.df_test, self.chromosome_features)

        X_train_features_array = np.array(X_train_features)
        X_test_features_array = np.array(X_test_features)

        X_train_features = scaler_features.fit_transform(X_train_features_array.reshape(-1, X_train_features_array.shape[-1])).reshape(X_train_features_array.shape).tolist()
        X_test_features = scaler_features.transform(X_test_features_array.reshape(-1, X_test_features_array.shape[-1])).reshape(X_test_features_array.shape).tolist()

        if CLASSIFICATION_TYPE == "Binary":
            model = self.build_model(self.chromosome_features, hyperparameter)
            model.fit(
                self.data_with_features_generator(X_train_signal, X_train_features, y_train),
                epochs=int(hyperparameter['epochs']),
                steps_per_epoch=len(X_train_signal),
                callbacks=[MyCallback()],
                batch_size=1,
                verbose=0,
            )

            y_test_real = []
            y_predict = []
            for i in range(len(X_test_signal)):
                y_test_real.append(y_test[i][0])

                predict = model.predict(self.data_with_features_generator(X_test_signal[i], X_test_features[i], y_test[i]), steps=len(X_test_signal[i]), batch_size=1)
                predict[predict >= 0.5] = 1
                predict[predict < 0.5] = 0

                predict = np.array(predict).flatten()
                predict[np.isnan(predict)] = 0

                y_predict.append(mode(predict))

        elif CLASSIFICATION_TYPE == "Category":
            encoder = OneHotEncoder(handle_unknown='ignore')
            y_train = encoder.fit_transform(np.array(y_train)).values.tolist()

            y_test_enconder = []
            for i in range(len(y_test)):
                y_test_enconder.append(encoder.transform(np.array(y_test[i])).values.tolist())

            model = self.build_model(self.chromosome_features, hyperparameter)

            model.fit(
                self.data_with_features_generator(X_train_signal, X_train_features, y_train),
                epochs=int(hyperparameter['epochs']),
                steps_per_epoch=len(X_train_signal),
                callbacks=[MyCallback()],
                batch_size=1,
                verbose=0,
            )

            y_test_real = []
            y_predict = []
            for i in range(len(X_test_signal)):
                predict_ = []
                y_test_real.append(np.array(y_test_enconder[i][0]).argmax())
                predict = model.predict(self.data_with_features_generator(X_test_signal[i], X_test_features[i], y_test_enconder[i]), steps=len(X_test_signal[i]), batch_size=1)
                for j in predict:
                    predict_.append(np.array(j).argmax())
                y_predict.append(mode(np.array(predict_)))

        print(f'\n PERFORMANCE')
        print(classification_report(y_test_real, y_predict, zero_division=0))
        print(confusion_matrix(y_test_real, y_predict))
        acc, f1_macro, f1_weighted, precision, recall = self.metrics(y_test_real, y_predict)

        print(f'\n Accuracy: {acc} \n')

        self.reset_tensorflow_keras_backend()
        
        fitness = f1_weighted if CLASSIFICATION_TYPE == 'Category' else acc

        return fitness