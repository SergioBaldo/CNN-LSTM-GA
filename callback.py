from datetime import datetime
import tensorflow as tf
import gc
import resource
from dotenv import load_dotenv, find_dotenv

import os 

load_dotenv(find_dotenv(), override=True)
CLASSIFICATION_TYPE = os.environ["CLASSIFICATION_TYPE"]

class MyCallback(tf.keras.callbacks.Callback):
    """
    Custom callback for TensorFlow Keras models to log training progress and manage resources.
    
    Attributes:
        fold (int): Current fold number in cross-validation.
        pacient (str): Identifier for the current patient.
        cwd (str): Current working directory.
        data_base (str): Database path.
    """
    
    def __init__(self, fold=None, pacient=None, cwd=None, data_base=None):
        """
        Initializes the callback with optional parameters for fold, patient, current working directory, and database path.
        
        Args:
            fold (int, optional): Current fold number in cross-validation. Defaults to None.
            pacient (str, optional): Identifier for the current patient. Defaults to None.
            cwd (str, optional): Current working directory. Defaults to None.
            data_base (str, optional): Database path. Defaults to None.
        """
        self.time_started = None
        self.time_finished = None
        self.time_curr_epoch = None
        self.num_epochs = 0
        self._loss, self._acc, self._val_loss, self._val_acc = [], [], [], []
        self.fold = fold
        self.pacient = pacient
        self.cwd = cwd
        self.data_base = data_base

    def on_train_begin(self, logs=None):
        """
        Called at the beginning of training.
        
        Args:
            logs (dict, optional): Logs from the training process. Defaults to None.
        """
        self.time_started = datetime.now()
        print(f'TRAINING STARTED | {self.time_started}\n')

    def on_train_end(self, logs=None):
        """
        Called at the end of training.
        
        Args:
            logs (dict, optional): Logs from the training process. Defaults to None.
        """
        self.time_finished = datetime.now()
        train_duration = str(self.time_finished - self.time_started)
        print(f'\nTRAINING FINISHED | {self.time_finished} | Duration: {train_duration}')
        
        
        if CLASSIFICATION_TYPE == "Binary":
            if logs:
                tl = f"Training loss:       {logs['loss']:.5f}"
                ta = f"Training accuracy:   {logs['accuracy']:.5f}"
                print('\n'.join([tl, ta]))
        elif CLASSIFICATION_TYPE == "Category":
            if logs:
                tl = f"Training loss:       {logs['loss']:.5f}"
                ta = f"Training accuracy:   {logs['categorical_accuracy']:.5f}"
                print('\n'.join([tl, ta]))

    def on_epoch_begin(self, epoch, logs=None):
        """
        Called at the beginning of an epoch.
        
        Args:
            epoch (int): Current epoch number.
            logs (dict, optional): Logs from the training process. Defaults to None.
        """
        self.time_curr_epoch = datetime.now()

    def on_epoch_end(self, epoch, logs=None):
        """
        Called at the end of an epoch.
        
        Args:
            epoch (int): Current epoch number.
            logs (dict, optional): Logs from the training process. Defaults to None.
        """
        self.num_epochs += 1
        epoch_dur = (datetime.now() - self.time_curr_epoch).total_seconds()
        
        
        if CLASSIFICATION_TYPE == "Binary":
            if logs:
                tl = logs.get('loss', None)
                ta = logs.get('accuracy', None)
                
                if tl is not None:
                    self._loss.append(tl)
                if ta is not None:
                    self._acc.append(ta)

                train_metrics = f"train_loss: {tl:.5f}, train_accuracy: {ta:.5f}" if tl is not None and ta is not None else "Metrics unavailable"

                if epoch % 10 == 0:
                    print(f"Epoch: {epoch:4} | Runtime: {epoch_dur:.3f}s | {train_metrics}")

        elif CLASSIFICATION_TYPE == "Category":
            if logs:
                tl = logs.get('loss', None)
                ta = logs.get('categorical_accuracy', None)
                
                if tl is not None:
                    self._loss.append(tl)
                if ta is not None:
                    self._acc.append(ta)

                train_metrics = f"train_loss: {tl:.5f}, train_accuracy: {ta:.5f}" if tl is not None and ta is not None else "Metrics unavailable"

                if epoch % 10 == 0:
                    print(f"Epoch: {epoch:4} | Runtime: {epoch_dur:.3f}s | {train_metrics}")
