#!/usr/bin/env python3
"""
ENHANCED CT-DBNN MODULE - Complete Prediction System with Feature Selection
BEAUTIFIED INTERFACE WITH COMPREHENSIVE PREDICTION CAPABILITIES
NOW WITH INCREMENTAL LEARNING AND FREEZE MECHANISM
PREDICTION AND TRAINING RUN IN COMPLEX SPACE; CLASS ORTHOGONALITY IS LEARNED (OR IMPOSED)
"""

import numpy as np
__version__ = "2027.01.02.2"   # checked by CT_DBNN_Colab_Demo.ipynb

# A GUI sets this to a callable (no arguments) that keeps its window alive; long loops call it between steps.
PROGRESS_HOOK = None





# ---------------------------------------------------------------------------------------------- model files
# A model file is a gzip-compressed pickle: the likelihood and weight tensors (n x bins x n x bins x classes)
# are nearly all zeros, so a 600 MB tensor set takes a few MB. Files written before 2027.01.02 are plain
# pickles; open_model_file() reads both (it looks at the first two bytes).
def open_model_file(path, mode='rb'):
    import gzip
    if 'w' in mode:
        return gzip.open(path, 'wb', compresslevel=1)
    with open(path, 'rb') as f:
        magic = f.read(2)
    return gzip.open(path, 'rb') if magic == b'\x1f\x8b' else open(path, 'rb')


def save_model_file(obj, path):
    """Write a compressed model file through a temporary file, so an interrupted save leaves the old file."""
    import pickle as _pickle
    tmp = str(path) + '.part'
    with open_model_file(tmp, 'wb') as f:
        _pickle.dump(obj, f, protocol=_pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_model_file(path):
    import pickle as _pickle
    with open_model_file(path, 'rb') as f:
        return _pickle.load(f)

def open_page(path):
    """Open an HTML page or URL in a new tab of the running browser (dbnn_browser.py; without it, Python's
    webbrowser in a new tab)."""
    try:
        from dbnn_browser import open_in_browser
        return open_in_browser(path)
    except ImportError:
        import os as _os
        import webbrowser as _wb
        p = str(path)
        return _wb.open_new_tab(p if p.startswith(("http://", "https://", "file://"))
                                else "file://" + _os.path.abspath(p))

def progress_tick():
    """Give a GUI a chance to redraw and show progress (no-op without a hook)."""
    hook = PROGRESS_HOOK
    if hook is not None:
        try:
            hook()
        except Exception:
            pass
import math
import time
import os
import sys
import argparse
import json
import pickle
from typing import Dict, Any, Optional, List, Tuple, Union
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from collections import Counter
import pandas as pd
import urllib.request
import zipfile
import io
import re

# Parallel processing imports
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import threading

# Optional imports for GUI
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
    from tkinter import simpledialog
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib
    matplotlib.use('TkAgg')
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False

import numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import threading
from numba import jit, prange
# Set by a Stop button (adaptive_ctdbnn.py): training ends at the end of the current epoch, keeping its best
# epoch. Cleared by whoever starts the next run.
STOP_TRAINING = threading.Event()
STOP_REASON = ["the user"]      # who asked: "the user" (⏹ Stop) or "the memory guard"
PARALLEL_MIN_SAMPLES = 5000      # training sets this large use every core in the epoch kernels
EPOCH_CALLBACK = None      # called after every epoch (a GUI uses it to stay responsive, so Stop is seen)

# GPU work goes through PyTorch (ct_dbnn_torch.py, backend 'torch' or 'auto'); CuPy is not needed.

# UCI Dataset Repository with metadata
UCI_DATASETS = {
    "iris": {
        "name": "Iris",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
        "description": "Classic iris flower dataset with 3 classes",
        "features": 4,
        "samples": 150,
        "best_accuracy": 0.973,
        "reference": "Fisher, R.A. (1936)"
    },
    "wine": {
        "name": "Wine",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data",
        "description": "Wine recognition data from chemical analysis",
        "features": 13,
        "samples": 178,
        "best_accuracy": 1.000,
        "reference": "Aeberhard, S. et al. (1992)"
    },
    "breast_cancer": {
        "name": "Breast Cancer Wisconsin",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data",
        "description": "Breast cancer diagnosis data",
        "features": 30,
        "samples": 569,
        "best_accuracy": 0.971,
        "reference": "Wolberg, W.H. et al. (1995)"
    },
    "diabetes": {
        "name": "Pima Indians Diabetes",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/pima-indians-diabetes/pima-indians-diabetes.data",
        "description": "Diabetes diagnosis in Pima Indian population",
        "features": 8,
        "samples": 768,
        "best_accuracy": 0.772,
        "reference": "Smith, J.W. et al. (1988)"
    }
}

class EnhancedGUI:
    """
    Enhanced GUI with UCI dataset support and hyperparameter management
    """
    def __init__(self):
        if not GUI_AVAILABLE:
            print("GUI libraries not available. Running in command-line mode.")
            return

        self.root = tk.Tk()
        self.root.title("Enhanced CT-DBNN Classifier")
        self.root.geometry("1200x800")

        # Configure style
        self.style = ttk.Style()
        self.style.configure('TNotebook.Tab', font=('Arial', 10, 'bold'))
        self.style.configure('Title.TLabel', font=('Arial', 12, 'bold'))
        self.style.configure('Subtitle.TLabel', font=('Arial', 10, 'bold'))

        # Model instance
        self.model = None
        self.current_dataset = None
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.feature_selection = {}

        self.create_widgets()

    def on_dataset_selected(self, event):
        """Handle dataset selection from combo box"""
        dataset_name = self.dataset_var.get()
        if dataset_name in UCI_DATASETS:
            info = UCI_DATASETS[dataset_name]
            self.display_dataset_info(info)

    def on_custom_dataset_entered(self, event):
        """Handle custom dataset entry"""
        self.fetch_custom_dataset()

    def load_uci_dataset(self):
        """Load selected UCI dataset"""
        dataset_name = self.dataset_var.get()
        if not dataset_name:
            messagebox.showwarning("Warning", "Please select a dataset")
            return

        try:
            self.update_status(f"Loading {dataset_name} dataset...")
            self.log_message(f"📥 Loading UCI dataset: {dataset_name}")
            self.current_dataset_name = dataset_name

            # Reset everything for fresh start
            self.reset_everything()

            # Load the dataset
            if dataset_name == "iris":
                data = load_iris()
            elif dataset_name == "wine":
                data = load_wine()
            elif dataset_name == "breast_cancer":
                data = load_breast_cancer()
            elif dataset_name == "diabetes":
                info = UCI_DATASETS["diabetes"]
                df = UCIDatasetLoader.download_uci_data(info)
                data = type('DiabetesData', (), {})()
                data.data = df.iloc[:, :-1].values
                data.target = df.iloc[:, -1].values
                data.feature_names = df.columns[:-1].tolist()
            else:
                # Try custom UCI dataset
                info = UCIDatasetLoader.load_any_uci_dataset(dataset_name)
                if info:
                    df = UCIDatasetLoader.download_uci_data(info)
                    if df is not None:
                        data = type('CustomData', (), {})()
                        data.data = df.iloc[:, :-1].values
                        data.target = df.iloc[:, -1].values
                        data.feature_names = df.columns[:-1].tolist()
                    else:
                        messagebox.showerror("Error", f"Could not download dataset: {dataset_name}")
                        return
                else:
                    messagebox.showerror("Error", f"Dataset {dataset_name} not found")
                    return

            self.current_dataset = data

            # Update available features list
            self.available_listbox.delete(0, tk.END)
            if hasattr(data, 'feature_names'):
                for feature in data.feature_names:
                    self.available_listbox.insert(tk.END, feature)
            elif hasattr(data, 'data'):
                n_features = data.data.shape[1]
                for i in range(n_features):
                    self.available_listbox.insert(tk.END, f'Feature_{i+1}')

            # Update target combos
            if hasattr(data, 'feature_names'):
                self.target_combo['values'] = data.feature_names
                self.pred_target_combo['values'] = data.feature_names

            # Update data preview
            self.update_data_preview(data.data, data.target if hasattr(data, 'target') else None)

            self.log_message(f"✅ Dataset loaded successfully: {dataset_name}")
            if hasattr(data, 'data'):
                self.log_message(f"   Samples: {data.data.shape[0]}, Features: {data.data.shape[1]}")

            # Try to auto-load hyperparameters
            self.auto_load_parameters()

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load dataset: {str(e)}")
            self.log_message(f"❌ Error loading dataset: {str(e)}")

    def fetch_custom_dataset(self):
        """Fetch custom UCI dataset by name"""
        dataset_name = self.custom_dataset_var.get().strip()
        if not dataset_name:
            messagebox.showwarning("Warning", "Please enter a dataset name")
            return

        try:
            self.update_status(f"Fetching {dataset_name} from UCI...")
            self.log_message(f"🌐 Fetching UCI dataset: {dataset_name}")

            info = UCIDatasetLoader.load_any_uci_dataset(dataset_name)
            if info:
                self.display_dataset_info(info)
                self.dataset_var.set('')  # Clear the predefined selection
                self.log_message(f"✅ Dataset info fetched: {info['name']}")
            else:
                messagebox.showwarning("Warning", f"Dataset '{dataset_name}' not found in UCI repository")
                self.log_message(f"❌ Dataset not found: {dataset_name}")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to fetch dataset info: {str(e)}")
            self.log_message(f"❌ Error fetching dataset: {str(e)}")

    def display_dataset_info(self, info):
        """Display dataset information in the info box"""
        self.dataset_info.config(state='normal')
        self.dataset_info.delete('1.0', tk.END)

        info_text = f"""Dataset: {info['name']}
    Description: {info['description']}
    Features: {info['features']}
    Samples: {info['samples']}
    Best Known Accuracy: {info['best_accuracy']}
    Reference: {info['reference']}
    URL: {info['url']}
    """
        self.dataset_info.insert('1.0', info_text)
        self.dataset_info.config(state='disabled')

    def save_model_file(self):
        """Save model to file with intelligent filename recommendations"""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "No trained model to save")
            return

        # Generate intelligent default filename
        default_filename = self._generate_model_filename("save")

        filepath = filedialog.asksaveasfilename(
            title="Save Model",
            defaultextension=".pkl",
            filetypes=[("Model files", "*.pkl"), ("All files", "*.*")],
            initialfile=default_filename
        )

        if filepath:
            try:
                self.model.save_model(filepath)
                self.log_message(f"✅ Model saved to: {filepath}")

                # Also save hyperparameters with matching name
                hp_filepath = filepath.replace('.pkl', '_hp.json')
                self.model.save_hyperparameters(hp_filepath)
                self.log_message(f"✅ Hyperparameters saved to: {hp_filepath}")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to save model: {str(e)}")
                self.log_message(f"❌ Error saving model: {str(e)}")

    def load_model_file(self):
        """Load model from file with intelligent filename suggestions"""
        # Generate suggested filename pattern for file dialog
        suggested_pattern = self._generate_model_filename("load") + "*.pkl"

        filepath = filedialog.askopenfilename(
            title="Load Model",
            filetypes=[
                ("Model files", "*.pkl"),
                ("Hyperparameter files", "*_hp.json"),
                ("All files", "*.*")
            ],
            initialfile=suggested_pattern
        )

        if filepath:
            try:
                if filepath.endswith('_hp.json'):
                    # Load hyperparameters only
                    self.model = ParallelCTDBNN()
                    self.model.load_hyperparameters(filepath)
                    self.log_message(f"✅ Hyperparameters loaded from: {filepath}")
                    self.log_message(f"   Configuration: {self.model.config}")

                    # Try to find corresponding model file
                    model_filepath = filepath.replace('_hp.json', '.pkl')
                    if os.path.exists(model_filepath):
                        response = messagebox.askyesno(
                            "Load Model",
                            f"Found corresponding model file:\n{os.path.basename(model_filepath)}\n\nDo you want to load the model too?"
                        )
                        if response:
                            self.model.load_model(model_filepath)
                            self.log_message(f"✅ Model loaded from: {model_filepath}")
                            self._update_gui_after_model_load()
                else:
                    # Load complete model
                    self.model = ParallelCTDBNN()
                    self.model.load_model(filepath)
                    self.log_message(f"✅ Model loaded from: {filepath}")
                    self._update_gui_after_model_load()

            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
                self.log_message(f"❌ Error loading model: {str(e)}")

    def _generate_model_filename(self, action_type="save"):
        """Generate intelligent filename based on dataset and model characteristics"""
        base_name = "untrained_model"

        # Try to get dataset name from various sources
        if hasattr(self, 'model') and self.model and hasattr(self.model, 'model_metadata'):
            dataset_name = self.model.model_metadata.get('data_name', 'unknown_dataset')
            base_name = dataset_name.replace(' ', '_').lower()
        elif hasattr(self, 'current_dataset') and self.current_dataset:
            if hasattr(self.current_dataset, 'name'):
                base_name = self.current_dataset.name.replace(' ', '_').lower()
            elif hasattr(self.current_dataset, '__class__'):
                base_name = self.current_dataset.__class__.__name__.lower()

        # Add model characteristics if available
        model_suffix = ""
        if hasattr(self, 'model') and self.model:
            if self.model.is_trained:
                accuracy = "untrained"
                if hasattr(self.model, 'training_history') and 'train_accuracy' in self.model.training_history:
                    acc = self.model.training_history['train_accuracy']
                    accuracy = f"acc{acc:.3f}".replace('0.', '').replace('.', '')
                elif hasattr(self.model, 'training_history') and 'test_accuracy' in self.model.training_history:
                    acc = self.model.training_history['test_accuracy']
                    accuracy = f"acc{acc:.3f}".replace('0.', '').replace('.', '')

                features = f"f{self.model.innodes}" if hasattr(self.model, 'innodes') else ""
                classes = f"c{self.model.outnodes}" if hasattr(self.model, 'outnodes') else ""

                model_suffix = f"_{features}_{classes}_{accuracy}"
            else:
                model_suffix = "_untrained"

        # Add timestamp for save operations to avoid overwrites
        if action_type == "save":
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            return f"{base_name}{model_suffix}_{timestamp}.pkl"
        else:
            # For load operations, suggest pattern without timestamp
            return f"{base_name}{model_suffix}"

    def _update_gui_after_model_load(self):
        """Update GUI elements after loading a model"""
        if not self.model:
            return

        # Update feature selection if model has feature names
        if hasattr(self.model, 'feature_names') and self.model.feature_names:
            self.auto_select_features()
            self.log_message(f"📊 Auto-selected features: {self.model.feature_names}")

        # Update hyperparameter controls if model has config
        if hasattr(self.model, 'config'):
            self._update_parameter_controls()

        # Update status
        dataset_name = getattr(self.model.model_metadata, 'data_name', 'unknown') if hasattr(self.model, 'model_metadata') else 'unknown'
        self.log_message(f"🎯 Loaded model: {dataset_name}, Features: {self.model.innodes}, Classes: {self.model.outnodes}")

    def _update_parameter_controls(self):
        """Update parameter controls from loaded model configuration"""
        if not hasattr(self, 'model') or not self.model or not hasattr(self.model, 'config'):
            return

        try:
            for key, var in self.param_vars.items():
                if key in self.model.config:
                    var.set(str(self.model.config[key]))

            self.log_message("✅ Hyperparameters updated from loaded model")

        except Exception as e:
            self.log_message(f"⚠️  Could not update all parameters: {e}")


    def update_data_preview(self, features, targets):
        """Update data preview treeview"""
        # Clear existing data
        for item in self.data_tree.get_children():
            self.data_tree.delete(item)

        if features is None:
            return

        n_features = features.shape[1]

        for i in range(n_features):
            feature_data = features[:, i]

            # Calculate statistics
            feature_type = "Numeric" if np.issubdtype(feature_data.dtype, np.number) else "Categorical"
            missing_count = np.sum(pd.isna(feature_data)) if hasattr(pd, 'isna') else np.sum(feature_data == None)
            unique_count = len(np.unique(feature_data))

            if np.issubdtype(feature_data.dtype, np.number):
                data_range = f"{np.min(feature_data):.3f} - {np.max(feature_data):.3f}"
            else:
                data_range = f"{unique_count} categories"

            # Get feature name
            if hasattr(self.current_dataset, 'feature_names') and i < len(self.current_dataset.feature_names):
                feature_name = self.current_dataset.feature_names[i]
            else:
                feature_name = f"Feature_{i+1}"

            self.data_tree.insert("", "end", values=(feature_name, feature_type, missing_count, unique_count, data_range))

    def reset_everything(self):
        """Reset all GUI state"""
        self.model = None
        self.current_dataset = None
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.feature_selection = {}

        # Clear lists
        self.available_listbox.delete(0, tk.END)
        self.selected_listbox.delete(0, tk.END)
        self.target_var.set('')

        # Clear data preview
        for item in self.data_tree.get_children():
            self.data_tree.delete(item)

        # Clear logs
        self.clear_logs()

    def clear_logs(self):
        """Clear all log text widgets"""
        for text_widget in [self.log_text, self.pred_results_text, self.results_text]:
            text_widget.config(state='normal')
            text_widget.delete('1.0', tk.END)
            text_widget.config(state='disabled')

    def log_message(self, message):
        """Add message to training log"""
        self.log_text.config(state='normal')
        self.log_text.insert(tk.END, message + '\n')
        self.log_text.see(tk.END)
        self.log_text.config(state='disabled')
        self.root.update()

    def update_status(self, message):
        """Update status bar"""
        self.status_var.set(message)
        self.root.update()

    def apply_parameters(self):
        """Apply hyperparameters from GUI"""
        try:
            self.model_config = {
                'resol': int(self.param_vars['resol'].get()),
                'use_complex_tensor': self.param_vars['use_complex_tensor'].get().lower() == 'true',
                'orthogonalize_weights': self.param_vars['orthogonalize_weights'].get().lower() == 'true',
                'smoothing_factor': float(self.param_vars['smoothing_factor'].get()),
                'parallel_processing': self.param_vars['parallel_processing'].get().lower() == 'true',
                'n_jobs': int(self.param_vars['n_jobs'].get()),
                'batch_size': int(self.param_vars['batch_size'].get()),
                'missing_value_placeholder': float(self.param_vars['missing_value_placeholder'].get()),
                'phase_mode': self.param_vars['phase_mode'].get().strip().lower(),
                'likelihood_form': self.param_vars['likelihood_form'].get().strip().lower(),
                'phase_seed': (None if self.param_vars['phase_seed'].get().strip().lower() in ('none', '')
                               else int(self.param_vars['phase_seed'].get())),
                'max_epochs': int(self.param_vars['max_epochs'].get()),
                'learning_rate': float(self.param_vars['learning_rate'].get()),
                'phase_learning_rate': float(self.param_vars['phase_learning_rate'].get()),
            }
            if self.model_config['phase_mode'] not in ('learned', 'imposed'):
                raise ValueError("Class Vectors must be 'learned' or 'imposed'")
            if self.model_config['likelihood_form'] not in ('class_conditional', 'posterior'):
                raise ValueError("Likelihood must be 'class_conditional' or 'posterior'")
            self.log_message("✅ Hyperparameters applied successfully")
        except Exception as e:
            messagebox.showerror("Error", f"Invalid parameter values: {str(e)}")
            self.log_message(f"❌ Error applying parameters: {str(e)}")

    def reset_parameters(self):
        """Reset parameters to defaults"""
        defaults = {
            'resol': '8',
            'use_complex_tensor': 'True',
            'orthogonalize_weights': 'True',
            'smoothing_factor': '1e-8',
            'parallel_processing': 'True',
            'n_jobs': '-1',
            'batch_size': '1000',
            'missing_value_placeholder': '-99999',
            'likelihood_form': 'class_conditional',
            'phase_mode': 'imposed',
            'phase_seed': '42',
            'max_epochs': '100',
            'learning_rate': '0.1',
            'phase_learning_rate': '0.3'
        }

        for key, value in defaults.items():
            self.param_vars[key].set(value)

        self.log_message("✅ Parameters reset to defaults")

    def save_parameters(self):
        """Save parameters to file"""
        filepath = filedialog.asksaveasfilename(
            title="Save Hyperparameters",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filepath:
            try:
                self.apply_parameters()  # Ensure current values are applied
                with open(filepath, 'w') as f:
                    json.dump(self.model_config, f, indent=2)
                self.log_message(f"✅ Hyperparameters saved to: {filepath}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save parameters: {str(e)}")

    def load_parameters(self):
        """Load parameters from file"""
        filepath = filedialog.askopenfilename(
            title="Load Hyperparameters",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filepath:
            try:
                with open(filepath, 'r') as f:
                    loaded_config = json.load(f)

                for key, value in loaded_config.items():
                    if key in self.param_vars:
                        self.param_vars[key].set(str(value))

                self.log_message(f"✅ Hyperparameters loaded from: {filepath}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load parameters: {str(e)}")

    def auto_load_parameters(self):
        """Auto-load parameters based on dataset"""
        if not hasattr(self, 'current_dataset'):
            return

        # Simple auto-config based on dataset size
        if hasattr(self.current_dataset, 'data'):
            n_samples, n_features = self.current_dataset.data.shape

            if n_features > 20:
                # High-dimensional data
                self.param_vars['resol'].set('6')
                self.param_vars['batch_size'].set('500')
            elif n_samples > 10000:
                # Large dataset
                self.param_vars['batch_size'].set('2000')

            self.log_message("✅ Auto-loaded parameters based on dataset characteristics")

    def compute_likelihoods(self):
        """Compute global likelihoods"""
        if not self.model:
            messagebox.showwarning("Warning", "Please initialize model first")
            return

        try:
            self.log_message("🔧 Computing global likelihoods...")
            self.model.compute_global_likelihoods(self.X_train, self.y_train)
            self.log_message("✅ Global likelihoods computed successfully")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to compute likelihoods: {str(e)}")
            self.log_message(f"❌ Error computing likelihoods: {str(e)}")

    def train_model(self):
        """Train the model"""
        if not self.model:
            messagebox.showwarning("Warning", "Please initialize model first")
            return

        try:
            self.log_message("🚀 Training model...")
            training_time = self.model.train(self.X_train, self.y_train)
            self.log_message(f"✅ Training completed in {training_time:.2f}s")
            self.log_message(f"🎯 Training accuracy: {self.model.training_history['train_accuracy']:.3f}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to train model: {str(e)}")
            self.log_message(f"❌ Error training model: {str(e)}")

    def evaluate_model(self):
        """Evaluate the model - UPDATED to handle no test split"""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "Please train a model first")
            return

        if self.X_test is None or self.y_test is None:
            messagebox.showwarning("Warning", "No test data available. Please enable train/test split during initialization.")
            return

        try:
            self.log_message("🔍 Evaluating model...")
            accuracy = self.model.evaluate(self.X_test, self.y_test)
            self.log_message(f"✅ Evaluation completed")
            self.log_message(f"🎯 Test accuracy: {accuracy:.3f}")

            self.results_text.config(state='normal')
            self.results_text.delete('1.0', tk.END)

            if hasattr(self.model, 'training_history') and 'train_accuracy' in self.model.training_history:
                train_acc = self.model.training_history['train_accuracy']
            else:
                train_acc = "N/A"

            results_summary = f"""MODEL EVALUATION RESULTS
    {'='*40}
    Dataset: {self.model.model_metadata['data_name']}
    Training Accuracy: {train_acc}
    Test Accuracy: {accuracy:.3f}
    Training Time: {self.model.training_history['training_time']:.2f}s
    Features: {self.model.innodes}
    Classes: {self.model.outnodes}
    Training Samples: {len(self.X_train)}
    Test Samples: {len(self.X_test)}
    """
            self.results_text.insert('1.0', results_summary)
            self.results_text.config(state='disabled')

        except Exception as e:
            messagebox.showerror("Error", f"Failed to evaluate model: {str(e)}")
            self.log_message(f"❌ Error evaluating model: {str(e)}")

    def show_feature_importance(self):
        """Show feature importance plot"""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "Please train a model first")
            return

        try:
            self.model.plot_feature_importance()
            self.log_message("✅ Feature importance plot displayed")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to show feature importance: {str(e)}")
            self.log_message(f"❌ Error showing feature importance: {str(e)}")

    def show_orthogonality(self, fmt='html'):
        """Show how the feature pairs' evidence became orthogonal, and where the remaining errors are."""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "Please train a model first")
            return
        if not getattr(self.model, 'phase_history', None):
            messagebox.showwarning("Warning", "No training history. Train the model first.")
            return
        try:
            name = getattr(self, 'current_dataset_name', None) or self.model.model_metadata.get('data_name', 'model')
            self.model.model_metadata['data_name'] = name
            path = self.model.visualize_orthogonality(os.path.join('visualizations', str(name)), fmt=fmt,
                                                      eval_features=self.X_test, eval_targets=self.y_test)
            h = self.model.training_history
            self.log_message(f"📐 Evidence-orthogonality visualisation: {path}")
            if h.get('evidence_R_start') is not None:
                self.log_message(f"   Mean |corr| between feature pairs within class: "
                                 f"{h['evidence_R_start']:.3f} -> {h['evidence_R_end']:.3f}")
            if messagebox.askyesno("Visualisation ready", f"Saved to:\n{path}\n\nOpen it now?"):
                open_in_browser(path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create orthogonality visualisation: {str(e)}")
            self.log_message(f"❌ Error creating orthogonality visualisation: {str(e)}")

    def show_phase_learning(self, fmt='html'):
        """Visualise how the class vectors became orthogonal during the last training run."""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "Please train a model first")
            return
        if not getattr(self.model, 'phase_history', None):
            messagebox.showwarning("Warning", "No orthogonality history. Train with the complex tensor "
                                              "and orthogonal weights enabled.")
            return
        try:
            name = getattr(self, 'current_dataset_name', None) or self.model.model_metadata.get('data_name', 'model')
            self.model.model_metadata['data_name'] = name
            path = self.model.visualize_phase_learning(os.path.join('visualizations', str(name)), fmt=fmt)
            h = self.model.training_history
            self.log_message(f"🧭 Phase-learning visualisation: {path}")
            self.log_message(f"   Orthogonality index {h.get('orthogonality_index', float('nan')):.4f}, "
                             f"interference {h.get('interference_ratio', float('nan')):.4f} "
                             f"({h.get('phase_mode', '?')})")
            if messagebox.askyesno("Visualisation ready", f"Saved to:\n{path}\n\nOpen it now?"):
                open_in_browser(path)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create phase visualisation: {str(e)}")
            self.log_message(f"❌ Error creating phase visualisation: {str(e)}")

    def show_confusion_matrix(self):
        """Show confusion matrix"""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "Please train a model first")
            return

        try:
            # Make predictions
            predictions = self.model.predict(self.X_test)
            targets_original = self.model.preprocessor.inverse_transform_targets(
                self.model.preprocessor.transform_targets(self.y_test)
            )

            # Create confusion matrix
            cm = confusion_matrix(targets_original, predictions)

            # Plot
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)

            # Add labels
            classes = np.unique(np.concatenate([targets_original, predictions]))
            ax.set(xticks=np.arange(cm.shape[1]),
                   yticks=np.arange(cm.shape[0]),
                   xticklabels=classes, yticklabels=classes,
                   title='Confusion Matrix',
                   ylabel='True label',
                   xlabel='Predicted label')

            # Add text annotations
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, format(cm[i, j], 'd'),
                           ha="center", va="center",
                           color="white" if cm[i, j] > thresh else "black")

            plt.tight_layout()
            plt.show()
            self.log_message("✅ Confusion matrix displayed")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to show confusion matrix: {str(e)}")
            self.log_message(f"❌ Error showing confusion matrix: {str(e)}")

    def export_results(self):
        """Export results to file"""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "No results to export")
            return

        filepath = filedialog.asksaveasfilename(
            title="Export Results",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if filepath:
            try:
                with open(filepath, 'w') as f:
                    f.write(f"CT-DBNN Model Results\n")
                    f.write(f"====================\n\n")
                    f.write(f"Dataset: {self.model.model_metadata['data_name']}\n")
                    f.write(f"Training Accuracy: {self.model.training_history['train_accuracy']:.3f}\n")
                    if 'test_accuracy' in self.model.training_history:
                        f.write(f"Test Accuracy: {self.model.training_history['test_accuracy']:.3f}\n")
                    f.write(f"Training Time: {self.model.training_history['training_time']:.2f}s\n")
                    f.write(f"Features: {self.model.innodes}\n")
                    f.write(f"Classes: {self.model.outnodes}\n")
                    f.write(f"\nHyperparameters:\n")
                    for key, value in self.model.config.items():
                        f.write(f"  {key}: {value}\n")

                self.log_message(f"✅ Results exported to: {filepath}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export results: {str(e)}")
                self.log_message(f"❌ Error exporting results: {str(e)}")
    #-------------For Command Line Inteface -----------
    def save_model(self, filepath=None):
        """Save the complete model state with intelligent default naming"""
        if filepath is None:
            # Generate intelligent default filename
            dataset_name = self.model_metadata.get('data_name', 'unknown_dataset').replace(' ', '_').lower()
            timestamp = time.strftime("%Y%m%d_%H%M%S")

            if self.is_trained:
                accuracy = "untrained"
                if 'train_accuracy' in self.training_history:
                    acc = self.training_history['train_accuracy']
                    accuracy = f"acc{acc:.3f}".replace('0.', '').replace('.', '')
                filepath = f"{dataset_name}_model_f{self.innodes}_c{self.outnodes}_{accuracy}_{timestamp}.pkl"
            else:
                filepath = f"{dataset_name}_untrained_{timestamp}.pkl"

        model_state = {
            'config': self.config,
            'preprocessor': self.preprocessor,
            'global_anti_net': self.global_anti_net,
            'binloc': self.binloc,
            'max_val': self.max_val,
            'min_val': self.min_val,
            'dmyclass': self.dmyclass,
            'resolution_arr': self.resolution_arr,
            'anti_wts': self.anti_wts,
            'complex_weights': self.complex_weights,
            'innodes': self.innodes,
            'outnodes': self.outnodes,
            'class_to_encoded': self.class_to_encoded,
            'encoded_to_class': self.encoded_to_class,
            'is_trained': self.is_trained,
            'likelihoods_computed': self.likelihoods_computed,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'training_features_norm': self.training_features_norm,
            'training_targets_encoded': self.training_targets_encoded,
            'training_history': self.training_history,
            'model_metadata': self.model_metadata,
            'selected_features': self.selected_features,
            'target_column_name': self.target_column_name
        }

        save_model_file(model_state, filepath)

        # Also save hyperparameters separately for easy access
        hp_filepath = filepath.replace('.pkl', '_hp.json')
        with open(hp_filepath, 'w') as f:
            json.dump(self.config, f, indent=2)

        print(f"✅ Model saved to {filepath}")
        print(f"✅ Hyperparameters saved to {hp_filepath}")
        print(f"✅ Feature names: {self.feature_names}")

        return filepath
    #-------------For Command Line Inteface -----------

    def create_widgets(self):
        """Create enhanced GUI with tabs"""
        # Main container frame to hold everything
        main_container = ttk.Frame(self.root)
        main_container.pack(fill='both', expand=True, padx=10, pady=10)

        # Create notebook for tabs
        notebook = ttk.Notebook(main_container)
        notebook.pack(fill='both', expand=True, pady=(0, 10))

        # Data Management Tab
        data_frame = ttk.Frame(notebook)
        notebook.add(data_frame, text="📊 Data Management")
        self.create_data_tab(data_frame)

        # Feature Selection Tab
        feature_frame = ttk.Frame(notebook)
        notebook.add(feature_frame, text="🎯 Feature Selection")
        self.create_feature_tab(feature_frame)

        # Hyperparameters Tab
        param_frame = ttk.Frame(notebook)
        notebook.add(param_frame, text="⚙️ Hyperparameters")
        self.create_parameters_tab(param_frame)

        # Training Tab
        train_frame = ttk.Frame(notebook)
        notebook.add(train_frame, text="🚀 Training")
        self.create_training_tab(train_frame)

        # Prediction Tab
        predict_frame = ttk.Frame(notebook)
        notebook.add(predict_frame, text="🔮 Prediction")
        self.create_prediction_tab(predict_frame)

        # Results Tab
        results_frame = ttk.Frame(notebook)
        notebook.add(results_frame, text="📈 Results")
        self.create_results_tab(results_frame)

        # Bottom frame for status and exit button
        bottom_frame = ttk.Frame(main_container)
        bottom_frame.pack(fill='x', side='bottom')

        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = ttk.Label(bottom_frame, textvariable=self.status_var, relief='sunken')
        status_bar.pack(side='left', fill='x', expand=True)

        # Exit button
        exit_button = ttk.Button(bottom_frame, text="Exit", command=self.exit_application)
        exit_button.pack(side='right', padx=(10, 0))

    def exit_application(self):
        """Exit the application"""
        if messagebox.askokcancel("Exit", "Are you sure you want to exit?"):
            self.root.destroy()

    def create_data_tab(self, parent):
        """Create data management tab with UCI dataset support"""
        # Main frame
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # UCI Dataset Selection
        uci_frame = ttk.LabelFrame(main_frame, text="🌐 UCI Dataset Repository", padding=10)
        uci_frame.pack(fill='x', pady=(0, 10))

        # Dataset selection combo
        ttk.Label(uci_frame, text="Select UCI Dataset:").grid(row=0, column=0, sticky='w', padx=(0, 10))
        self.dataset_var = tk.StringVar()
        dataset_combo = ttk.Combobox(uci_frame, textvariable=self.dataset_var,
                                   values=list(UCI_DATASETS.keys()), state='readonly')
        dataset_combo.grid(row=0, column=1, sticky='ew', padx=(0, 10))
        dataset_combo.bind('<<ComboboxSelected>>', self.on_dataset_selected)

        # Custom UCI dataset entry
        ttk.Label(uci_frame, text="Or enter UCI dataset name:").grid(row=1, column=0, sticky='w', padx=(0, 10), pady=(10, 0))
        self.custom_dataset_var = tk.StringVar()
        custom_entry = ttk.Entry(uci_frame, textvariable=self.custom_dataset_var, width=20)
        custom_entry.grid(row=1, column=1, sticky='ew', padx=(0, 10), pady=(10, 0))
        custom_entry.bind('<Return>', self.on_custom_dataset_entered)

        # Load UCI button
        ttk.Button(uci_frame, text="Load Dataset",
                  command=self.load_uci_dataset).grid(row=0, column=2, padx=(0, 10))
        ttk.Button(uci_frame, text="Fetch Custom Dataset",
                  command=self.fetch_custom_dataset).grid(row=1, column=2, padx=(0, 10), pady=(10, 0))

        # Dataset info display
        self.dataset_info = scrolledtext.ScrolledText(uci_frame, height=6, width=80)
        self.dataset_info.grid(row=2, column=0, columnspan=3, sticky='ew', pady=(10, 0))
        self.dataset_info.insert('1.0', "Select a dataset to view information...")
        self.dataset_info.config(state='disabled')

        # Configure grid weights
        uci_frame.columnconfigure(1, weight=1)

        # Local File Loading
        local_frame = ttk.LabelFrame(main_frame, text="💾 Local Files", padding=10)
        local_frame.pack(fill='x', pady=(0, 10))

        ttk.Button(local_frame, text="Load CSV File",
                  command=self.load_csv_file).pack(side='left', padx=(0, 10))
        ttk.Button(local_frame, text="Load Model",
                  command=self.load_model_file).pack(side='left', padx=(0, 10))
        ttk.Button(local_frame, text="Save Model",
                  command=self.save_model_file).pack(side='left')
        # In create_data_tab method, add this button:
        ttk.Button(local_frame, text="Set Feature Names",
                  command=self.set_feature_names).pack(side='left', padx=(10, 0))

        # Data Preview
        preview_frame = ttk.LabelFrame(main_frame, text="👀 Data Preview", padding=10)
        preview_frame.pack(fill='both', expand=True)

        # Create treeview for data display
        columns = ("Feature", "Type", "Missing", "Unique", "Range")
        self.data_tree = ttk.Treeview(preview_frame, columns=columns, show='headings', height=12)

        for col in columns:
            self.data_tree.heading(col, text=col)
            self.data_tree.column(col, width=120)

        # Scrollbars
        v_scroll = ttk.Scrollbar(preview_frame, orient='vertical', command=self.data_tree.yview)
        h_scroll = ttk.Scrollbar(preview_frame, orient='horizontal', command=self.data_tree.xview)
        self.data_tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        self.data_tree.pack(side='left', fill='both', expand=True)
        v_scroll.pack(side='right', fill='y')
        h_scroll.pack(side='bottom', fill='x')

    def create_feature_tab(self, parent):
        """Create feature selection tab"""
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Feature selection frame
        feature_frame = ttk.LabelFrame(main_frame, text="Feature Selection", padding=10)
        feature_frame.pack(fill='both', expand=True)

        # Instructions
        ttk.Label(feature_frame, text="Select features for training and specify target column:",
                 font=('Arial', 10, 'bold')).pack(anchor='w', pady=(0, 10))

        # Feature selection area
        selection_frame = ttk.Frame(feature_frame)
        selection_frame.pack(fill='both', expand=True)

        # Left side - Available features
        available_frame = ttk.LabelFrame(selection_frame, text="Available Features", padding=10)
        available_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))

        self.available_listbox = tk.Listbox(available_frame, selectmode=tk.MULTIPLE, height=15)
        available_scroll = ttk.Scrollbar(available_frame, orient='vertical', command=self.available_listbox.yview)
        self.available_listbox.configure(yscrollcommand=available_scroll.set)
        self.available_listbox.pack(side='left', fill='both', expand=True)
        available_scroll.pack(side='right', fill='y')

        # Right side - Selected features and target
        selected_frame = ttk.LabelFrame(selection_frame, text="Selection", padding=10)
        selected_frame.pack(side='right', fill='both', expand=True)

        # Selected features
        ttk.Label(selected_frame, text="Selected Features:").pack(anchor='w')
        self.selected_listbox = tk.Listbox(selected_frame, height=8)
        selected_scroll = ttk.Scrollbar(selected_frame, orient='vertical', command=self.selected_listbox.yview)
        self.selected_listbox.configure(yscrollcommand=selected_scroll.set)
        self.selected_listbox.pack(fill='both', expand=True, pady=(5, 10))
        selected_scroll.pack(side='right', fill='y')

        # Target selection
        target_frame = ttk.Frame(selected_frame)
        target_frame.pack(fill='x', pady=(10, 0))

        ttk.Label(target_frame, text="Target Column:").pack(side='left', padx=(0, 10))
        self.target_var = tk.StringVar()
        self.target_combo = ttk.Combobox(target_frame, textvariable=self.target_var, state='readonly')
        self.target_combo.pack(side='left', fill='x', expand=True)

        # Control buttons
        button_frame = ttk.Frame(feature_frame)
        button_frame.pack(fill='x', pady=10)

        ttk.Button(button_frame, text="Add Selected",
                  command=self.add_features).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Remove Selected",
                  command=self.remove_features).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Select All",
                  command=self.select_all_features).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Clear All",
                  command=self.clear_features).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Auto-Select from Model",
                  command=self.auto_select_features).pack(side='left')

        # Apply button
        ttk.Button(feature_frame, text="Apply Feature Selection",
                  command=self.apply_feature_selection, style='Accent.TButton').pack(pady=10)

    def create_parameters_tab(self, parent):
        """Create hyperparameter configuration tab"""
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Parameter frame
        param_frame = ttk.LabelFrame(main_frame, text="Model Hyperparameters", padding=10)
        param_frame.pack(fill='both', expand=True)

        # Parameter entries
        self.param_vars = {}
        parameters = [
            ('resol', 'Resolution', '8', 'Number of bins for feature discretization (4-16)'),
            ('use_complex_tensor', 'Use Complex Tensor', 'True', 'Enable complex tensor operations'),
            ('orthogonalize_weights', 'Orthogonal Weights', 'True', 'Use orthogonal weight initialization'),
            ('smoothing_factor', 'Smoothing Factor', '1e-8', 'Laplace smoothing for probabilities'),
            ('parallel_processing', 'Parallel Processing', 'True', 'Enable parallel computation'),
            ('n_jobs', 'Number of Jobs', '-1', 'Number of parallel workers (-1 for all)'),
            ('batch_size', 'Batch Size', '1000', 'Batch size for processing'),
            ('missing_value_placeholder', 'Missing Value', '-99999', 'Placeholder for missing values'),
            ('likelihood_form', 'Likelihood', 'class_conditional',
             "class_conditional = P(cell|class), prior once (original DBNN); posterior = P(class|cell)"),
            ('phase_mode', 'Class Vectors', 'imposed', "imposed = DFT vectors (plain DBNN product); learned = random start, rotated apart"),
            ('phase_seed', 'Phase Seed', '42', 'Seed for the random initial class vectors (None = random)'),
            ('max_epochs', 'Max Epochs', '100', 'Training epochs per train() call'),
            ('learning_rate', 'Boost Gain', '0.1', 'Magnitude boost per misclassification'),
            ('phase_learning_rate', 'Orthogonalisation Rate', '0.3', 'Step size for rotating class vectors apart')
        ]

        for i, (key, label, default, help_text) in enumerate(parameters):
            ttk.Label(param_frame, text=label).grid(row=i, column=0, sticky='w', padx=(0, 10), pady=5)
            var = tk.StringVar(value=default)
            entry = ttk.Entry(param_frame, textvariable=var, width=15)
            entry.grid(row=i, column=1, sticky='w', padx=(0, 20), pady=5)
            ttk.Label(param_frame, text=help_text, foreground='gray').grid(row=i, column=2, sticky='w', pady=5)
            self.param_vars[key] = var

        # Button frame
        button_frame = ttk.Frame(param_frame)
        button_frame.grid(row=len(parameters), column=0, columnspan=3, pady=20)

        ttk.Button(button_frame, text="Apply Parameters",
                  command=self.apply_parameters).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Reset to Defaults",
                  command=self.reset_parameters).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Save Parameters",
                  command=self.save_parameters).pack(side='left', padx=(0, 10))
        ttk.Button(button_frame, text="Load Parameters",
                  command=self.load_parameters).pack(side='left')
        ttk.Button(button_frame, text="Auto-load Parameters",
                  command=self.auto_load_parameters).pack(side='left', padx=(10, 0))

    def create_training_tab(self, parent):
        """Create training interface tab with configurable train/test split"""
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Training configuration frame
        config_frame = ttk.LabelFrame(main_frame, text="Training Configuration", padding=10)
        config_frame.pack(fill='x', pady=(0, 10))

        # Train/test split configuration
        split_frame = ttk.Frame(config_frame)
        split_frame.pack(fill='x', pady=5)

        self.enable_split_var = tk.BooleanVar(value=False)
        self.split_checkbox = ttk.Checkbutton(split_frame, text="Enable Train/Test Split",
                                             variable=self.enable_split_var,
                                             command=self.toggle_split_config)
        self.split_checkbox.pack(side='left', padx=(0, 20))

        self.split_label = ttk.Label(split_frame, text="Training Percentage:")
        self.split_label.pack(side='left', padx=(0, 10))

        self.train_split_var = tk.DoubleVar(value=80.0)
        self.train_split_spin = ttk.Spinbox(split_frame, from_=10, to=100, increment=5,
                                           textvariable=self.train_split_var, width=5,
                                           state='disabled')
        self.train_split_spin.pack(side='left', padx=(0, 10))

        self.percent_label = ttk.Label(split_frame, text="%")
        self.percent_label.pack(side='left')

        # Training controls
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill='x', pady=(0, 10))

        ttk.Button(control_frame, text="Initialize Model",
                  command=self.initialize_model).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="Compute Likelihoods",
                  command=self.compute_likelihoods).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="Train Model",
                  command=self.train_model).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="Evaluate Model",
                  command=self.evaluate_model).pack(side='left')

        # Progress frame
        progress_frame = ttk.LabelFrame(main_frame, text="Training Progress", padding=10)
        progress_frame.pack(fill='x', pady=(0, 10))

        self.progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100)
        progress_bar.pack(fill='x', pady=5)

        self.progress_label = ttk.Label(progress_frame, text="Ready")
        self.progress_label.pack()

        # Log output
        log_frame = ttk.LabelFrame(main_frame, text="Training Log", padding=10)
        log_frame.pack(fill='both', expand=True)

        self.log_text = scrolledtext.ScrolledText(log_frame, height=15)
        self.log_text.pack(fill='both', expand=True)
        self.log_text.config(state='disabled')

    def toggle_split_config(self):
        """Enable/disable train split configuration based on checkbox"""
        if self.enable_split_var.get():
            self.train_split_spin.config(state='normal')
            self.split_label.config(foreground='black')
            self.percent_label.config(foreground='black')
        else:
            self.train_split_spin.config(state='disabled')
            self.split_label.config(foreground='gray')
            self.percent_label.config(foreground='gray')


    def create_prediction_tab(self, parent):
        """Create prediction interface tab"""
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Prediction controls
        control_frame = ttk.LabelFrame(main_frame, text="Prediction Controls", padding=10)
        control_frame.pack(fill='x', pady=(0, 10))

        # File selection
        file_frame = ttk.Frame(control_frame)
        file_frame.pack(fill='x', pady=5)

        ttk.Button(file_frame, text="Select Prediction File",
                  command=self.select_prediction_file).pack(side='left', padx=(0, 10))
        self.pred_file_var = tk.StringVar(value="No file selected")
        ttk.Label(file_frame, textvariable=self.pred_file_var).pack(side='left')

        # Options frame
        options_frame = ttk.Frame(control_frame)
        options_frame.pack(fill='x', pady=5)

        ttk.Label(options_frame, text="Has Target Column:").pack(side='left', padx=(0, 10))
        self.has_target_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(options_frame, variable=self.has_target_var,
                       command=self.toggle_target_selection).pack(side='left', padx=(0, 20))

        ttk.Label(options_frame, text="Target Column:").pack(side='left', padx=(0, 10))
        self.pred_target_var = tk.StringVar()
        self.pred_target_combo = ttk.Combobox(options_frame, textvariable=self.pred_target_var, state='disabled')
        self.pred_target_combo.pack(side='left', fill='x', expand=True, padx=(0, 20))

        # Prediction button
        ttk.Button(control_frame, text="Run Prediction",
                  command=self.run_prediction, style='Accent.TButton').pack(pady=10)

        # Results display
        results_frame = ttk.LabelFrame(main_frame, text="Prediction Results", padding=10)
        results_frame.pack(fill='both', expand=True)

        self.pred_results_text = scrolledtext.ScrolledText(results_frame, height=15)
        self.pred_results_text.pack(fill='both', expand=True)
        self.pred_results_text.config(state='disabled')

    def create_results_tab(self, parent):
        """Create results visualization tab"""
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # Results controls
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill='x', pady=(0, 10))

        ttk.Button(control_frame, text="Show Feature Importance",
                  command=self.show_feature_importance).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="Show Confusion Matrix",
                  command=self.show_confusion_matrix).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="Export Results",
                  command=self.export_results).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="🧭 Phase Learning (interactive)",
                  command=lambda: self.show_phase_learning('html')).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="🧭 Phase Learning (PNG)",
                  command=lambda: self.show_phase_learning('png')).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="📐 Evidence Orthogonality (interactive)",
                  command=lambda: self.show_orthogonality('html')).pack(side='left', padx=(0, 10))
        ttk.Button(control_frame, text="📐 Evidence Orthogonality (PNG)",
                  command=lambda: self.show_orthogonality('png')).pack(side='left')

        # Results display
        results_frame = ttk.LabelFrame(main_frame, text="Model Results", padding=10)
        results_frame.pack(fill='both', expand=True)

        self.results_text = scrolledtext.ScrolledText(results_frame, height=20)
        self.results_text.pack(fill='both', expand=True)
        self.results_text.config(state='disabled')

    # Feature selection methods
    def add_features(self):
        """Add selected features to training set"""
        selected = self.available_listbox.curselection()
        for idx in selected:
            feature = self.available_listbox.get(idx)
            if feature not in self.selected_listbox.get(0, tk.END):
                self.selected_listbox.insert(tk.END, feature)

    def remove_features(self):
        """Remove selected features from training set"""
        selected = self.selected_listbox.curselection()
        for idx in reversed(selected):
            self.selected_listbox.delete(idx)

    def select_all_features(self):
        """Select all available features"""
        self.selected_listbox.delete(0, tk.END)
        for i in range(self.available_listbox.size()):
            self.selected_listbox.insert(tk.END, self.available_listbox.get(i))

    def clear_features(self):
        """Clear all selected features"""
        self.selected_listbox.delete(0, tk.END)

    def auto_select_features(self):
        """Auto-select features from loaded model"""
        if self.model and hasattr(self.model, 'feature_names'):
            self.clear_features()
            for feature in self.model.feature_names:
                self.selected_listbox.insert(tk.END, feature)
            self.log_message("✅ Auto-selected features from loaded model")
        else:
            messagebox.showwarning("Warning", "No model loaded or model has no feature names")

    def apply_feature_selection(self):
        """Apply feature selection to current dataset"""
        selected_features = list(self.selected_listbox.get(0, tk.END))
        target_column = self.target_var.get()

        if not selected_features:
            messagebox.showwarning("Warning", "Please select at least one feature")
            return

        if not target_column:
            messagebox.showwarning("Warning", "Please select a target column")
            return

        # Store selection
        self.feature_selection = {
            'features': selected_features,
            'target': target_column
        }

        self.log_message(f"✅ Feature selection applied: {len(selected_features)} features, target: {target_column}")

        # Update prediction target combo
        self.pred_target_combo['values'] = selected_features
        if target_column in selected_features:
            self.pred_target_var.set(target_column)

    def toggle_target_selection(self):
        """Enable/disable target selection based on checkbox"""
        if self.has_target_var.get():
            self.pred_target_combo.config(state='readonly')
        else:
            self.pred_target_combo.config(state='disabled')
            self.pred_target_var.set('')

    def select_prediction_file(self):
        """Select file for prediction"""
        filepath = filedialog.askopenfilename(
            title="Select file for prediction",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filepath:
            self.pred_file_var.set(filepath)
            # Load column names for target selection
            try:
                df = pd.read_csv(filepath, nrows=1)
                self.pred_target_combo['values'] = list(df.columns)
            except Exception as e:
                self.log_message(f"❌ Error reading file: {e}")

    def run_prediction(self):
        """Run prediction on selected file"""
        if not self.model or not self.model.is_trained:
            messagebox.showwarning("Warning", "Please train a model first")
            return

        filepath = self.pred_file_var.get()
        if not filepath or filepath == "No file selected":
            messagebox.showwarning("Warning", "Please select a prediction file")
            return

        try:
            self.log_message(f"🔮 Running prediction on: {os.path.basename(filepath)}")

            # Determine features to use
            features_to_use = None
            if self.model.selected_features:
                features_to_use = self.model.selected_features
            elif self.feature_selection:
                features_to_use = self.feature_selection['features']

            # Determine target column
            target_column = None
            if self.has_target_var.get():
                target_column = self.pred_target_var.get()

            # Run prediction
            results_df = self.model.predict_on_file(
                filepath=filepath,
                features_to_use=features_to_use,
                has_target=self.has_target_var.get(),
                target_column=target_column
            )

            # Display results summary
            self.pred_results_text.config(state='normal')
            self.pred_results_text.delete('1.0', tk.END)

            summary = f"""PREDICTION RESULTS
{'='*50}
File: {os.path.basename(filepath)}
Samples: {len(results_df)}
Features used: {len(features_to_use) if features_to_use else 'All available'}

Confidence Statistics:
- Minimum: {results_df['Confidence'].min():.3f}
- Maximum: {results_df['Confidence'].max():.3f}
- Average: {results_df['Confidence'].mean():.3f}

Top 5 Predictions (by confidence):
"""
            for i, (idx, row) in enumerate(results_df.head().iterrows()):
                summary += f"{i+1}. {row['Prediction']} (Confidence: {row['Confidence']:.3f})\n"

            self.pred_results_text.insert('1.0', summary)
            self.pred_results_text.config(state='disabled')

            self.log_message("✅ Prediction completed successfully")

        except Exception as e:
            self.log_message(f"❌ Prediction failed: {e}")
            messagebox.showerror("Error", f"Prediction failed: {e}")


    def load_csv_file(self):
        """Load custom CSV file with feature selection - FIXED to use actual column names"""
        try:
            filepath = filedialog.askopenfilename(
                title="Select CSV file",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
            if not filepath:
                return

            self.update_status("Loading CSV file...")
            self.log_message(f"📥 Loading CSV file: {filepath}")

            # Reset everything for fresh start
            self.reset_everything()

            # Load CSV
            self.current_csv_path = filepath
            df = pd.read_csv(filepath)

            # CRITICAL FIX: Store the actual column names for model training
            self.actual_feature_names = [col for col in df.columns if col != 'target']  # Adjust target column name as needed
            self.actual_target_name = 'target'  # Adjust as needed

            # Update available features list
            self.available_listbox.delete(0, tk.END)
            for col in df.columns:
                self.available_listbox.insert(tk.END, col)

            # Update target combos
            self.target_combo['values'] = list(df.columns)
            self.pred_target_combo['values'] = list(df.columns)

            # Store as dataset-like object WITH PROPER FEATURE NAMES
            data = type('CSVData', (), {})()
            data.data = df[self.actual_feature_names].values
            data.target = df[self.actual_target_name].values if self.actual_target_name in df.columns else None
            data.feature_names = self.actual_feature_names  # CRITICAL: Store actual feature names
            data.columns = list(df.columns)
            data.name = os.path.basename(filepath).replace('.csv', '')

            self.current_dataset = data
            self.current_dataset_name = data.name

            # Update data preview
            self.update_data_preview(df.values, None)

            self.log_message(f"✅ CSV loaded successfully")
            self.log_message(f"   Columns: {len(df.columns)}")
            self.log_message(f"   Samples: {len(df)}")
            self.log_message(f"   Feature names: {self.actual_feature_names}")
            self.update_status(f"Loaded CSV dataset")

            # Try to auto-load hyperparameters
            self.auto_load_parameters()

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {str(e)}")
            self.log_message(f"❌ Error loading CSV: {str(e)}")
    def set_feature_names(self):
        """Manually set feature names for the current dataset"""
        if not hasattr(self, 'current_dataset'):
            messagebox.showwarning("Warning", "Please load a dataset first")
            return

        current_names = getattr(self.current_dataset, 'feature_names', [])
        new_names = simpledialog.askstring(
            "Set Feature Names",
            f"Enter feature names (comma-separated):\nCurrent: {current_names}",
            initialvalue=", ".join(current_names) if current_names else ""
        )

        if new_names:
            feature_names = [name.strip() for name in new_names.split(',')]
            if hasattr(self.current_dataset, 'data'):
                n_features = self.current_dataset.data.shape[1]
                if len(feature_names) != n_features:
                    messagebox.showerror("Error", f"Number of feature names ({len(feature_names)}) doesn't match number of features ({n_features})")
                    return

            self.current_dataset.feature_names = feature_names
            self.log_message(f"✅ Feature names set to: {feature_names}")

    def initialize_model(self):
        """Initialize model with current parameters and feature selection - UPDATED with optional split"""
        if not hasattr(self, 'current_dataset'):
            messagebox.showwarning("Warning", "Please load a dataset first")
            return

        try:
            self.apply_parameters()

            # Apply feature selection if specified
            if self.feature_selection:
                selected_features = self.feature_selection['features']
                target_column = self.feature_selection['target']

                if hasattr(self.current_dataset, 'columns'):
                    df = pd.read_csv(self.current_csv_path)
                    features_df = df[selected_features]
                    targets = df[target_column]

                    if self.enable_split_var.get():
                        test_size = (100 - self.train_split_var.get()) / 100.0
                        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                            features_df.values, targets.values,
                            test_size=test_size,
                            random_state=42,
                            stratify=targets
                        )
                        self.log_message(f"✅ Data split: {self.train_split_var.get()}% training, {100-self.train_split_var.get()}% testing")
                        self.log_message(f"   Training samples: {len(self.X_train)}")
                        self.log_message(f"   Testing samples: {len(self.X_test)}")
                    else:
                        self.X_train = features_df.values
                        self.y_train = targets.values
                        self.X_test = None
                        self.y_test = None
                        self.log_message("✅ Using 100% of data for training (no test split)")
                        self.log_message(f"   Training samples: {len(self.X_train)}")

                    self.model = ParallelCTDBNN(self.model_config)
                    self.model.compute_global_likelihoods(self.X_train, self.y_train, selected_features)
                    self.model.selected_features = selected_features
                    self.model.target_column_name = target_column

                else:
                    messagebox.showwarning("Warning", "Feature selection only available for CSV files")
                    return
            else:
                if hasattr(self.current_dataset, 'data'):
                    features = self.current_dataset.data
                    targets = getattr(self.current_dataset, 'target', None)

                    feature_names = getattr(self.current_dataset, 'feature_names', None)
                    if feature_names is None and hasattr(self.current_dataset, 'columns'):
                        feature_names = [col for col in self.current_dataset.columns if col != 'target']

                    if targets is not None:
                        if self.enable_split_var.get():
                            test_size = (100 - self.train_split_var.get()) / 100.0
                            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                                features, targets,
                                test_size=test_size,
                                random_state=42,
                                stratify=targets
                            )
                            self.log_message(f"✅ Data split: {self.train_split_var.get()}% training, {100-self.train_split_var.get()}% testing")
                            self.log_message(f"   Training samples: {len(self.X_train)}")
                            self.log_message(f"   Testing samples: {len(self.X_test)}")
                        else:
                            self.X_train = features
                            self.y_train = targets
                            self.X_test = None
                            self.y_test = None
                            self.log_message("✅ Using 100% of data for training (no test split)")
                            self.log_message(f"   Training samples: {len(self.X_train)}")

                        self.model = ParallelCTDBNN(self.model_config)
                        self.model.compute_global_likelihoods(self.X_train, self.y_train, feature_names)

                    else:
                        self.log_message("⚠️  No target available for this dataset")
                        return

            self.log_message("✅ Model initialized successfully")
            self.log_message(f"   Configuration: {self.model_config}")
            if hasattr(self.model, 'feature_names'):
                self.log_message(f"   Actual feature names: {self.model.feature_names}")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize model: {str(e)}")
            self.log_message(f"❌ Error initializing model: {str(e)}")

    def run(self):
        """Run the GUI application"""
        if GUI_AVAILABLE:
            self.root.mainloop()
        else:
            print("GUI not available. Use command-line interface.")


class UCIDatasetLoader:
    """Loader for fetching any UCI dataset by name"""

    @staticmethod
    def fetch_dataset_info(dataset_name):
        """Fetch dataset information from UCI repository"""
        try:
            # Try to find dataset in UCI repository
            base_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            dataset_urls = [
                f"{base_url}{dataset_name}/{dataset_name}.data",
                f"{base_url}{dataset_name.replace('-', '_')}/{dataset_name.replace('-', '_')}.data",
                f"{base_url}{dataset_name}/data.csv",
                f"{base_url}{dataset_name.replace('-', '_')}/data.csv"
            ]

            for url in dataset_urls:
                try:
                    response = urllib.request.urlopen(url)
                    if response.status == 200:
                        return {
                            "name": dataset_name.replace('_', ' ').title(),
                            "url": url,
                            "description": f"UCI {dataset_name} dataset",
                            "features": "Unknown",
                            "samples": "Unknown",
                            "best_accuracy": "Unknown",
                            "reference": "UCI Repository"
                        }
                except:
                    continue

            return None
        except Exception as e:
            print(f"Error fetching dataset info: {e}")
            return None

    @staticmethod
    def load_any_uci_dataset(dataset_name):
        """Load any UCI dataset by name"""
        try:
            # First try predefined datasets
            if dataset_name in UCI_DATASETS:
                return UCI_DATASETS[dataset_name]

            # Try to fetch from UCI repository
            info = UCIDatasetLoader.fetch_dataset_info(dataset_name)
            if info:
                return info
            else:
                # Try common variations
                variations = [
                    dataset_name,
                    dataset_name.replace('-', ''),
                    dataset_name.replace('_', ''),
                    dataset_name.replace('-', '_'),
                    dataset_name.replace('_', '-')
                ]

                for var in variations:
                    info = UCIDatasetLoader.fetch_dataset_info(var)
                    if info:
                        return info

            return None

        except Exception as e:
            print(f"Error loading UCI dataset: {e}")
            return None

    @staticmethod
    def download_uci_data(dataset_info):
        """Download and parse UCI dataset data"""
        try:
            url = dataset_info['url']
            response = urllib.request.urlopen(url)
            content = response.read().decode('utf-8')

            # Try to parse as CSV
            try:
                # Try different delimiters
                for delimiter in [',', '\t', ';', ' ']:
                    try:
                        from io import StringIO
                        df = pd.read_csv(StringIO(content), delimiter=delimiter, header=None)
                        if df.shape[1] > 1:  # Valid dataset with multiple columns
                            return df
                    except:
                        continue
            except:
                pass

            # If CSV parsing fails, try space-separated
            lines = content.strip().split('\n')
            data = []
            for line in lines:
                if line.strip() and not line.startswith('@') and not line.startswith('#'):
                    # Clean the line and split by whitespace
                    cleaned_line = re.sub(r'\s+', ' ', line.strip())
                    row = cleaned_line.split(' ')
                    # Filter out empty strings
                    row = [x for x in row if x]
                    if row:
                        data.append(row)

            if data:
                # Find maximum columns
                max_cols = max(len(row) for row in data)
                # Pad rows with fewer columns
                for i, row in enumerate(data):
                    if len(row) < max_cols:
                        data[i] = row + [np.nan] * (max_cols - len(row))

                return pd.DataFrame(data)
            else:
                return None

        except Exception as e:
            print(f"Error downloading UCI data: {e}")
            return None


class DataPreprocessor:
    """
    Comprehensive data preprocessing with CONSISTENT label encoding
    ALWAYS preserves and uses original feature names - NO DUMMY NAMES
    """
    def __init__(self, missing_value_placeholder=-99999):
        self.missing_value_placeholder = missing_value_placeholder
        self.feature_encoders = {}  # encoders for each feature column
        self.target_encoder = None  # encoder for target column
        self.target_decoder = None  # decoder for target column
        self.labels_locked = False  # True once a saved label map is in use: never refit
        self.feature_columns = None  # Store original feature names
        self.target_column = None
        self.original_dtypes = {}
        self.is_fitted = False

    def fit_transform_features(self, features, feature_names=None):
        """Fit and transform features with label encoding and missing value handling"""
        if isinstance(features, pd.DataFrame):
            # ALWAYS use DataFrame column names - PRESERVE ORIGINAL NAMES
            self.feature_columns = list(features.columns)
            print(f"🔧 Using DataFrame column names: {self.feature_columns}")
            result = self._fit_transform_dataframe(features)
        elif isinstance(features, np.ndarray):
            # FORCE use of provided feature names - NO DUMMY NAMES
            if feature_names is not None:
                self.feature_columns = feature_names
                print(f"🔧 Using provided feature names: {self.feature_columns}")
            else:
                # If no names provided, try to extract from the data object
                n_features = features.shape[1]
                if hasattr(features, 'columns'):
                    self.feature_columns = list(features.columns)
                    print(f"🔧 Using data.columns: {self.feature_columns}")
                elif hasattr(features, 'feature_names'):
                    self.feature_columns = features.feature_names
                    print(f"🔧 Using data.feature_names: {self.feature_columns}")
                elif hasattr(features, 'feature_names_in_'):
                    # For newer sklearn datasets
                    self.feature_columns = list(features.feature_names_in_)
                    print(f"🔧 Using data.feature_names_in_: {self.feature_columns}")
                else:
                    # LAST RESORT: Use descriptive names that indicate source
                    self.feature_columns = [f'Feature_{i+1}' for i in range(n_features)]
                    print(f"⚠️  No feature names found. Using: {self.feature_columns}")
            result = self._fit_transform_array(features)
        else:
            # Convert to numpy array and process
            features_array = np.array(features)
            if feature_names is not None:
                self.feature_columns = feature_names
                print(f"🔧 Using provided feature names: {self.feature_columns}")
            else:
                n_features = features_array.shape[1]
                self.feature_columns = [f'Feature_{i+1}' for i in range(n_features)]
                print(f"⚠️  No feature names provided. Using: {self.feature_columns}")
            result = self._fit_transform_array(features_array)

        self.is_fitted = True
        return result

    def _fit_transform_dataframe(self, df):
        """Fit and transform DataFrame features - PRESERVE ORIGINAL COLUMN NAMES"""
        self.feature_columns = list(df.columns)
        self.original_dtypes = df.dtypes.to_dict()

        processed_data = df.copy()
        self.feature_encoders = {}

        for col in df.columns:
            # Handle missing values
            if df[col].isna().any():
                processed_data[col] = df[col].fillna(self.missing_value_placeholder)

            # Convert to numeric if possible, otherwise use label encoding
            if df[col].dtype == 'object' or isinstance(df[col].dtype, pd.CategoricalDtype):
                # Label encoding for categorical data
                unique_vals = processed_data[col].unique()
                encoder = {val: idx for idx, val in enumerate(unique_vals)}
                self.feature_encoders[col] = encoder
                processed_data[col] = processed_data[col].map(encoder)
            else:
                # Keep numeric data as is, but store identity encoder
                self.feature_encoders[col] = 'numeric'

        return processed_data.values.astype(np.float64)

    def _fit_transform_array(self, array):
        """Fit and transform numpy array features - USE ORIGINAL FEATURE NAMES"""
        processed_data = array.copy().astype(object)
        n_samples, n_features = array.shape

        # CRITICAL: Use stored feature columns - NO DUMMY NAMES
        if self.feature_columns is None:
            self.feature_columns = [f'Column_{i+1}' for i in range(n_features)]
            print(f"⚠️  No feature columns set. Using: {self.feature_columns}")

        self.feature_encoders = {}

        for col_idx in range(n_features):
            col_name = self.feature_columns[col_idx]
            col_data = array[:, col_idx]

            # Handle missing values
            missing_mask = pd.isna(col_data) if hasattr(pd, 'isna') else (
                (col_data == None) | ((isinstance(col_data, str)) & ((col_data == 'NaN') | (col_data == 'NA') | (col_data == '')))
            )
            if np.any(missing_mask):
                processed_data[missing_mask, col_idx] = self.missing_value_placeholder

            # Check if column needs encoding (non-numeric)
            try:
                # Try to convert to numeric
                numeric_data = pd.to_numeric(processed_data[:, col_idx], errors='coerce')
                non_numeric_mask = pd.isna(numeric_data)
                if np.any(non_numeric_mask):
                    # Contains non-numeric values, need encoding
                    unique_vals = np.unique(processed_data[:, col_idx])
                    encoder = {val: idx for idx, val in enumerate(unique_vals)}
                    self.feature_encoders[col_name] = encoder  # Use column name as key
                    for i, val in enumerate(processed_data[:, col_idx]):
                        processed_data[i, col_idx] = encoder.get(val, 0)
                else:
                    # All numeric
                    processed_data[:, col_idx] = numeric_data
                    self.feature_encoders[col_name] = 'numeric'  # Use column name as key
            except:
                # Fallback: treat as categorical
                unique_vals = np.unique(processed_data[:, col_idx])
                encoder = {val: idx for idx, val in enumerate(unique_vals)}
                self.feature_encoders[col_name] = encoder  # Use column name as key
                for i, val in enumerate(processed_data[:, col_idx]):
                    processed_data[i, col_idx] = encoder.get(val, 0)

        return processed_data.astype(np.float64)

    def transform_features(self, features):
        """Transform features using fitted encoders - HANDLE COLUMN NAMES PROPERLY"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first")

        if isinstance(features, pd.DataFrame):
            return self._transform_dataframe(features)
        elif isinstance(features, np.ndarray):
            return self._transform_array(features)
        else:
            features_array = np.array(features)
            return self._transform_array(features_array)

    def _transform_dataframe(self, df):
        """Transform DataFrame features using fitted encoders - USE EXACT TRAINING COLUMN NAMES AND ORDER"""
        processed_data = df.copy()

        # CRITICAL: Check if all required columns are present
        missing_columns = []
        for fitted_col in self.feature_columns:  # Use stored feature columns in training order
            if fitted_col not in df.columns:
                missing_columns.append(fitted_col)

        if missing_columns:
            raise ValueError(f"Missing columns in prediction data: {missing_columns}. "
                           f"Available columns: {list(df.columns)}. "
                           f"Expected columns (in training order): {self.feature_columns}")

        # Process only the columns that were fitted, in the exact training order
        for col in self.feature_columns:
            # Handle missing values
            if df[col].isna().any():
                processed_data[col] = df[col].fillna(self.missing_value_placeholder)

            # Apply encoding if needed
            if self.feature_encoders[col] != 'numeric':
                encoder = self.feature_encoders[col]
                processed_data[col] = processed_data[col].map(
                    lambda x: encoder.get(x, 0) if x in encoder else 0
                )

        # Ensure we return only the columns that were fitted, in the CORRECT TRAINING ORDER
        processed_data = processed_data[self.feature_columns]
        return processed_data.values.astype(np.float64)

    def _transform_array(self, array):
        """Transform numpy array features using fitted encoders"""
        processed_data = array.copy().astype(object)
        n_samples, n_features = array.shape

        # Check if number of features matches
        if n_features != len(self.feature_columns):
            raise ValueError(f"Number of features ({n_features}) doesn't match fitted features ({len(self.feature_columns)})")

        for col_idx in range(n_features):
            col_name = self.feature_columns[col_idx]

            if col_name not in self.feature_encoders:
                raise ValueError(f"Column '{col_name}' not seen during fitting. Available columns: {list(self.feature_encoders.keys())}")

            col_data = array[:, col_idx]

            # Handle missing values
            missing_mask = pd.isna(col_data) if hasattr(pd, 'isna') else (
                (col_data == None) | ((isinstance(col_data, str)) & ((col_data == 'NaN') | (col_data == 'NA') | (col_data == '')))
            )
            if np.any(missing_mask):
                processed_data[missing_mask, col_idx] = self.missing_value_placeholder

            # Apply encoding if needed
            if self.feature_encoders[col_name] != 'numeric':
                encoder = self.feature_encoders[col_name]
                for i, val in enumerate(processed_data[:, col_idx]):
                    processed_data[i, col_idx] = encoder.get(val, 0)
            else:
                # Convert to numeric
                try:
                    processed_data[:, col_idx] = pd.to_numeric(processed_data[:, col_idx], errors='coerce')
                    processed_data[pd.isna(processed_data[:, col_idx]), col_idx] = self.missing_value_placeholder
                except:
                    processed_data[:, col_idx] = self.missing_value_placeholder

        return processed_data.astype(np.float64)

    @staticmethod
    def _plain(v):
        """numpy scalar -> plain Python value, so label maps compare and serialise consistently."""
        return v.item() if hasattr(v, 'item') else v

    def fit_transform_targets(self, targets):
        """
        Encode class labels (strings or numbers) as 1..K.
        An encoder that is already fitted is REUSED whenever every label in `targets` is known to it,
        so the same label always gets the same code. If it is locked (a saved label map was loaded),
        unknown labels raise an error instead of silently refitting. Otherwise a new map is fitted,
        in sorted order of the labels.
        """
        targets_data = self._extract_targets(targets)
        if self.target_encoder:
            unknown = {self._plain(v) for v in np.unique(targets_data)} - set(self.target_encoder)
            if not unknown:
                return self.transform_targets(targets_data)
            if self.labels_locked:
                raise ValueError(f"Labels not in the saved label map: {sorted(map(str, unknown))[:10]}. "
                                 f"Known: {list(self.target_encoder)[:10]}")
        self.target_encoder = {}
        self.target_decoder = {}

        unique_vals = np.unique(targets_data)
        for idx, val in enumerate(unique_vals):
            encoded_val = float(idx + 1)
            self.target_encoder[self._plain(val)] = encoded_val
            self.target_decoder[encoded_val] = self._plain(val)

        encoded = np.array([self.target_encoder[self._plain(val)] for val in targets_data])
        return encoded.astype(np.float64)

    # ---- persistent label map -------------------------------------------------------------
    def label_map(self):
        """[{'code': 1.0, 'label': ...}, ...] in code order (JSON-ready)."""
        if not self.target_decoder:
            return []
        return [{'code': float(c), 'label': self._plain(self.target_decoder[c])}
                for c in sorted(self.target_decoder)]

    def save_label_map(self, path):
        with open(path, 'w') as f:
            json.dump({'labels': self.label_map()}, f, indent=2, default=str)
        return path

    def load_label_map(self, path_or_list, lock=True):
        """Use a saved label map (file path, or the list from label_map()) and lock it."""
        entries = path_or_list
        if isinstance(path_or_list, (str, os.PathLike)):
            with open(path_or_list) as f:
                entries = json.load(f)['labels']
        entries = sorted(entries, key=lambda e: float(e['code']))        # class slots follow code order
        self.target_encoder = {e['label']: float(e['code']) for e in entries}
        self.target_decoder = {float(e['code']): e['label'] for e in entries}
        self.labels_locked = bool(lock)
        return self

    def transform_targets(self, targets):
        """Transform targets using fitted encoder"""
        if self.target_encoder is None:
            raise ValueError("Target encoder not fitted")

        targets_data = self._extract_targets(targets)
        encoded = np.array([self.target_encoder.get(self._plain(val), 0.0) for val in targets_data])
        return encoded.astype(np.float64)

    def inverse_transform_targets(self, encoded_targets):
        """Convert encoded targets back to original labels"""
        if self.target_decoder is None:
            raise ValueError("Target decoder not fitted")

        if isinstance(encoded_targets, (pd.Series, pd.DataFrame)):
            original = encoded_targets.map(lambda x: self.target_decoder.get(x, "Unknown"))
        else:
            original = np.array([self.target_decoder.get(x, "Unknown") for x in encoded_targets])

        return original

    def _extract_targets(self, targets):
        """Extract targets array from various input types"""
        if isinstance(targets, np.ndarray):
            return targets
        elif isinstance(targets, pd.Series):
            return targets.values
        elif isinstance(targets, pd.DataFrame):
            return targets.values.flatten()
        else:
            try:
                return np.array(targets)
            except:
                raise ValueError(f"Unsupported targets type: {type(targets)}")

    def get_feature_info(self):
        """Get information about feature encoding"""
        info = {
            'missing_value_placeholder': self.missing_value_placeholder,
            'feature_encoders': {},
            'target_encoder': self.target_encoder,
            'target_decoder': self.target_decoder,
            'is_fitted': self.is_fitted
        }

        for col, encoder in self.feature_encoders.items():
            if encoder == 'numeric':
                info['feature_encoders'][col] = 'numeric'
            else:
                info['feature_encoders'][col] = {
                    'type': 'categorical',
                    'mapping': encoder,
                    'num_categories': len(encoder)
                }

        return info

    def get_feature_names(self):
        """Get original feature names"""
        return self.feature_columns

    def __getstate__(self):
        """Return state for pickling"""
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        """Restore state from pickling"""
        self.__dict__.update(state)



# ============================================================================
# Complex orthogonal class representations
#
# At every feature pair (i, l) each class k owns a unit vector u_ilk in C^K.
# The weight of a cell (i, b_i, l, b_l) for class k is |W| * u_ilk.
# Two classes interfere through their overlap  <u_j, u_k> = sum_n conj(u_j[n]) u_k[n].
#
#   score_j(x) = sum_cells sum_k  e_k * Re<u_j, u_k>,   e_k = log P(k|cell) + log|W_k|
#
# When the K vectors at every pair are orthonormal, Re<u_j,u_k> = delta_jk and
# score_j = sum_cells e_j, i.e. P(j|x) is the normalised PRODUCT of the pairwise
# probabilities. Any remaining overlap appears as cross-class interference.
#
# 'imposed' mode sets u_ilk to the DFT rows exp(i n theta_k)/sqrt(K) (orthogonal by
# construction). 'learned' mode starts from random unit vectors and the training
# samples rotate them apart. The overlap energy sum |<u_j,u_k>|^2 on unit vectors
# has no spurious local minima (Benedetto & Fickus 2003), so it reaches orthogonality.
# ============================================================================

def make_core_model(config=None):
    """
    The CT-DBNN core model for config['backend']:
      'numba' (default): ParallelCTDBNN, compiled CPU code;
      'torch': ct_dbnn_torch.TorchCTDBNN, scoring and boosting in PyTorch (GPU when present);
      'auto':  torch when PyTorch is installed and a GPU is present, else numba.
    Both give the same results and the same saved-model format.
    """
    config = dict(config or {})
    backend = str(config.get('backend', 'auto')).lower()
    if backend in ('torch', 'auto'):
        try:
            import ct_dbnn_torch
            if backend == 'torch' or ct_dbnn_torch.gpu_available():
                return ct_dbnn_torch.TorchCTDBNN(config)
            pass                                   # backend 'auto' without a GPU: Numba
        except ImportError as e:
            print(f"⚠️ PyTorch backend unavailable ({e}); using the Numba backend")
    config['backend'] = 'numba'
    return ParallelCTDBNN(config)


def overlap_table(class_vectors, K):
    """Complex Gram tensor C[i, l, j, k] = <u_ilj, u_ilk> for classes j,k (0-based)."""
    V = class_vectors[:, :, 1:K + 1, :]
    return np.einsum('ilja,ilka->iljk', np.conj(V), V)


@jit(nopython=True, parallel=True, nogil=True, cache=True)
def _complex_scores_numba(global_anti_net, mag, Gtab, features_norm, bins,
                          n_features, K, missing_value, lik_mode, class_norm, logprior, logp_out):
    """
    Class probabilities in the complex orthogonal representation.
    Gtab[i, l, j, k] = Re<u_ilj, u_ilk>.
    lik_mode 1 (class-conditional, original DBNN): L = P(cell | k) = count_k / N_k, and the
    class prior is added once (logprior). lik_mode 0: L = P(k | cell) = count_k / count.
    Returns probabilities and per-sample |direct| and |cross-talk| totals; the log-probabilities (which do
    not round to 0 and 1 as the probabilities do) are written into logp_out (n_samples x K).
    """
    n_samples = features_norm.shape[0]
    probabilities = np.zeros((n_samples, K))
    direct = np.zeros(n_samples)
    cross = np.zeros(n_samples)

    for s in prange(n_samples):
        scores = np.zeros(K)
        e = np.zeros(K)
        d_acc = 0.0
        c_acc = 0.0
        for i in range(n_features):
            if features_norm[s, i] == missing_value:
                continue
            fi = i + 1
            bi = bins[s, i] + 1
            for l in range(n_features):
                if features_norm[s, l] == missing_value:
                    continue
                fl = l + 1
                bl = bins[s, l] + 1
                total = global_anti_net[fi, bi, fl, bl, 0]
                for k in range(K):
                    if lik_mode == 1:
                        lik = global_anti_net[fi, bi, fl, bl, k + 1] / class_norm[fi, fl, k + 1]
                    elif total > 0:
                        lik = global_anti_net[fi, bi, fl, bl, k + 1] / total
                    else:
                        lik = 1.0 / K
                    m = mag[fi, bi, fl, bl, k + 1]
                    if lik > 0.0 and m > 0.0:
                        e[k] = math.log(lik) + math.log(m)
                    else:
                        e[k] = 0.0
                for j in range(K):
                    for k in range(K):
                        contrib = e[k] * Gtab[fi, fl, j, k]
                        scores[j] += contrib
                        if k == j:
                            d_acc += abs(contrib)
                        else:
                            c_acc += abs(contrib)
        for j in range(K):
            scores[j] += logprior[j]          # class prior, applied once (0 for lik_mode 0)
        mx = scores[0]
        for j in range(1, K):
            if scores[j] > mx:
                mx = scores[j]
        tot = 0.0
        for j in range(K):
            v = math.exp(scores[j] - mx)
            probabilities[s, j] = v
            tot += v
        for j in range(K):
            probabilities[s, j] /= tot
            logp_out[s, j] = scores[j] - mx - math.log(tot)
        direct[s] = d_acc
        cross[s] = c_acc
    return probabilities, direct, cross


@jit(nopython=True, parallel=True, nogil=True, cache=True)
def _complex_scores_loo_numba(global_anti_net, mag, Gtab, features_norm, bins, true_k,
                              n_features, K, missing_value, lik_mode, class_norm, class_counts, floor, logp_out):
    """
    As _complex_scores_numba, for samples whose own counts are in global_anti_net: each sample's own
    contribution (1 in its class channel and in the cell total, for every ordered pair of its observed
    features; 1 in its class's pair normaliser and in its class count) is left out (leave-one-out).
    true_k = 0 scores the sample unchanged. Counts are floored at `floor`.
    """
    n_samples = features_norm.shape[0]
    probabilities = np.zeros((n_samples, K))
    ntot = 0.0
    for k in range(K):
        ntot += class_counts[k]
    for s in prange(n_samples):
        tk = true_k[s]
        scores = np.zeros(K)
        e = np.zeros(K)
        for i in range(n_features):
            if features_norm[s, i] == missing_value:
                continue
            fi = i + 1
            bi = bins[s, i] + 1
            for l in range(n_features):
                if features_norm[s, l] == missing_value:
                    continue
                fl = l + 1
                bl = bins[s, l] + 1
                total = global_anti_net[fi, bi, fl, bl, 0]
                if tk > 0:
                    total = max(total - 1.0, floor)
                for k in range(K):
                    c = global_anti_net[fi, bi, fl, bl, k + 1]
                    if k + 1 == tk:
                        c = max(c - 1.0, floor)
                    if lik_mode == 1:
                        nrm = class_norm[fi, fl, k + 1]
                        if k + 1 == tk:
                            nrm = max(nrm - 1.0, floor)
                        lik = c / nrm
                    elif total > 0:
                        lik = c / total
                    else:
                        lik = 1.0 / K
                    m = mag[fi, bi, fl, bl, k + 1]
                    if lik > 0.0 and m > 0.0:
                        e[k] = math.log(lik) + math.log(m)
                    else:
                        e[k] = 0.0
                for j in range(K):
                    for k in range(K):
                        scores[j] += e[k] * Gtab[fi, fl, j, k]
        if lik_mode == 1:
            for j in range(K):
                cj = class_counts[j]
                nt = ntot
                if j + 1 == tk:
                    cj = max(cj - 1.0, floor)
                if tk > 0:
                    nt = ntot - 1.0
                scores[j] += math.log(max(cj, floor) / max(nt, floor))
        mx = scores[0]
        for j in range(1, K):
            if scores[j] > mx:
                mx = scores[j]
        tot = 0.0
        for j in range(K):
            v = math.exp(scores[j] - mx)
            probabilities[s, j] = v
            tot += v
        for j in range(K):
            probabilities[s, j] /= tot
            logp_out[s, j] = scores[j] - mx - math.log(tot)
    return probabilities


@jit(nopython=True, nogil=True, cache=True)
def _count_pairs_numba_serial(anti_net, features_norm, bins, true_k, n_features, missing_value):
    """
    Likelihood counts: for every sample with at least one observed feature and a known class slot k,
    and every ordered pair (i, l) of its observed features (i = l included), add 1 to
    anti_net[i+1, b_i+1, l+1, b_l+1, k] and to the cell total (channel 0).
    Sequential (cells are shared between samples). Returns the number of samples counted.
    """
    n_samples = features_norm.shape[0]
    valid = 0
    for s in range(n_samples):
        observed = 0
        for i in range(n_features):
            if features_norm[s, i] != missing_value:
                observed += 1
        if observed == 0:
            continue
        valid += 1
        k = true_k[s]
        if k < 1:
            continue
        for i in range(n_features):
            if features_norm[s, i] == missing_value:
                continue
            fi = i + 1
            bi = bins[s, i] + 1
            for l in range(n_features):
                if features_norm[s, l] == missing_value:
                    continue
                fl = l + 1
                bl = bins[s, l] + 1
                anti_net[fi, bi, fl, bl, k] += 1.0
                anti_net[fi, bi, fl, bl, 0] += 1.0
    return valid


@jit(nopython=True, nogil=True, cache=True)
def _boost_and_orthogonalise_numba_serial(mag, class_vectors, features_norm, bins, true_k, probs,
                                   n_features, K, missing_value, gain, phase_rate,
                                   learn_phase, min_w):
    """
    One epoch over THIS round's training samples (sequential: cells are shared).
      * Magnitude (DBNN difference boosting), misclassified samples only:
            |W_t| += gain * (1 - P_t / P_q)            at each active cell
      * Orientation (learned orthogonalisation), every sample, weight
            w = max(1 - P_t, min_w), at each active feature pair, for k != t:
            a = <u_t, u_k>;  u_t -= rate*w*conj(a)*u_k;  u_k -= rate*w*a*u_t;  renormalise
        (a gradient step on |<u_t, u_k>|^2 that keeps both vectors on the unit sphere)
    """
    n_samples = features_norm.shape[0]
    n_boost = 0
    ut = np.zeros(K, dtype=np.complex128)
    uk = np.zeros(K, dtype=np.complex128)
    for s in range(n_samples):
        t = true_k[s]
        if t < 1:
            continue
        q = 1
        pq = probs[s, 0]
        for k in range(2, K + 1):
            if probs[s, k - 1] > pq:
                pq = probs[s, k - 1]
                q = k
        pt = probs[s, t - 1]
        misclassified = q != t
        delta = 0.0
        if misclassified:
            delta = gain * (1.0 - pt / pq) if pq > 0 else gain
            n_boost += 1
        w = 1.0 - pt
        if w < min_w:
            w = min_w
        step = phase_rate * w

        for i in range(n_features):
            if features_norm[s, i] == missing_value:
                continue
            fi = i + 1
            bi = bins[s, i] + 1
            for l in range(n_features):
                if features_norm[s, l] == missing_value:
                    continue
                fl = l + 1
                bl = bins[s, l] + 1
                if misclassified:
                    mag[fi, bi, fl, bl, t] += delta
                if not learn_phase:
                    continue
                for k in range(1, K + 1):
                    if k == t:
                        continue
                    a = 0j
                    for n in range(K):
                        a += class_vectors[fi, fl, t, n].conjugate() * class_vectors[fi, fl, k, n]
                    nt = 0.0
                    nk = 0.0
                    for n in range(K):
                        ut[n] = class_vectors[fi, fl, t, n] - step * a.conjugate() * class_vectors[fi, fl, k, n]
                        uk[n] = class_vectors[fi, fl, k, n] - step * a * class_vectors[fi, fl, t, n]
                        nt += ut[n].real * ut[n].real + ut[n].imag * ut[n].imag
                        nk += uk[n].real * uk[n].real + uk[n].imag * uk[n].imag
                    nt = math.sqrt(nt)
                    nk = math.sqrt(nk)
                    for n in range(K):
                        class_vectors[fi, fl, t, n] = ut[n] / nt
                        class_vectors[fi, fl, k, n] = uk[n] / nk
    return n_boost


# ---------------------------------------------------------------------------------------------- all cores
# The two kernels above go through the samples one after another, on one core. Every sample writes only to
# the cells of its own feature pairs (i, l), and in the boosting epoch its weight and step come from the
# probabilities fixed at the start of the epoch. So each core can take the rows of one feature i and go through
# the samples in the same order: every cell receives the same updates in the same order as before, and the
# results are bit-identical, on as many cores as Numba has (numba.set_num_threads).

@jit(nopython=True, parallel=True, nogil=True, cache=True)
def _count_pairs_numba(anti_net, features_norm, bins, true_k, n_features, missing_value):
    """Likelihood counts, in parallel over the first feature of each pair (see above). Returns the number of
    samples with at least one observed feature."""
    n_samples = features_norm.shape[0]
    valid = 0
    for s in range(n_samples):
        for i in range(n_features):
            if features_norm[s, i] != missing_value:
                valid += 1
                break
    for i in prange(n_features):
        fi = i + 1
        for s in range(n_samples):
            k = true_k[s]
            if k < 1 or features_norm[s, i] == missing_value:
                continue
            bi = bins[s, i] + 1
            for l in range(n_features):
                if features_norm[s, l] == missing_value:
                    continue
                fl = l + 1
                bl = bins[s, l] + 1
                anti_net[fi, bi, fl, bl, k] += 1.0
                anti_net[fi, bi, fl, bl, 0] += 1.0
    return valid


@jit(nopython=True, parallel=True, nogil=True, cache=True)
def _boost_and_orthogonalise_numba(mag, class_vectors, features_norm, bins, true_k, probs,
                                   n_features, K, missing_value, gain, phase_rate,
                                   learn_phase, min_w):
    """One boosting epoch (as _boost_and_orthogonalise_numba_serial), in parallel over feature pairs (i, l):
    each pair's cells and class vectors belong to it alone, so the results are bit-identical."""
    n_samples = features_norm.shape[0]
    delta = np.zeros(n_samples)
    step = np.zeros(n_samples)
    mis = np.zeros(n_samples, dtype=np.bool_)
    n_boost = 0
    for s in range(n_samples):
        t = true_k[s]
        if t < 1:
            continue
        q = 1
        pq = probs[s, 0]
        for k in range(2, K + 1):
            if probs[s, k - 1] > pq:
                pq = probs[s, k - 1]
                q = k
        pt = probs[s, t - 1]
        if q != t:
            mis[s] = True
            delta[s] = gain * (1.0 - pt / pq) if pq > 0 else gain
            n_boost += 1
        w = 1.0 - pt
        if w < min_w:
            w = min_w
        step[s] = phase_rate * w
    for p in prange(n_features * n_features):           # one feature pair (i, l) per task: 121 for 11 features
        i = p // n_features
        l = p % n_features
        ut = np.zeros(K, dtype=np.complex128)
        uk = np.zeros(K, dtype=np.complex128)
        fi = i + 1
        fl = l + 1
        for s in range(n_samples):
            t = true_k[s]
            if t < 1 or features_norm[s, i] == missing_value or features_norm[s, l] == missing_value:
                continue
            bi = bins[s, i] + 1
            bl = bins[s, l] + 1
            st = step[s]
            if True:
                if mis[s]:
                    mag[fi, bi, fl, bl, t] += delta[s]
                if not learn_phase:
                    continue
                for k in range(1, K + 1):
                    if k == t:
                        continue
                    a = 0j
                    for n in range(K):
                        a += class_vectors[fi, fl, t, n].conjugate() * class_vectors[fi, fl, k, n]
                    nt = 0.0
                    nk = 0.0
                    for n in range(K):
                        ut[n] = class_vectors[fi, fl, t, n] - st * a.conjugate() * class_vectors[fi, fl, k, n]
                        uk[n] = class_vectors[fi, fl, k, n] - st * a * class_vectors[fi, fl, t, n]
                        nt += ut[n].real * ut[n].real + ut[n].imag * ut[n].imag
                        nk += uk[n].real * uk[n].real + uk[n].imag * uk[n].imag
                    nt = math.sqrt(nt)
                    nk = math.sqrt(nk)
                    for n in range(K):
                        class_vectors[fi, fl, t, n] = ut[n] / nt
                        class_vectors[fi, fl, k, n] = uk[n] / nk
    return n_boost


class ParallelCTDBNN:
    """
    Optimized CT-DBNN with CONSISTENT label handling across all operations
    ALWAYS uses original feature names - NO DUMMY NAMES
    NOW WITH INCREMENTAL LEARNING SUPPORT AND FREEZE MECHANISM
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = {
            'resol': 128,
            'train_scoring': 'leave_one_out',   # training samples scored without their own counts (see _train_eval)
            'use_complex_tensor': True,
            'orthogonalize_weights': True,
            'smoothing_factor': 1e-8,
            'parallel_processing': True,
            'n_jobs': -1,
            'batch_size': 1000,
            'missing_value_placeholder': -99999,
            'label_map_file': None,          # saved label map (JSON) to reuse: same label -> same code
            'use_gpu': False,
            'chunk_size': 1000,
            'freeze_likelihoods': True,  # NEW: Default freeze state
            'freeze_weights': False,      # NEW: Default weights un-freeze state
            # Complex-space (orthogonal basis) prediction and training
            'complex_prediction': True,   # predict through the complex orthogonal path
            'likelihood_form': 'class_conditional',
                                          # 'class_conditional': original DBNN, P(cell | class) per
                                          #     feature pair with the class prior applied once
                                          # 'posterior': P(class | cell) per pair (prior repeats per pair)
            'orthogonality_sample': 5000, # max training samples used to measure evidence orthogonality
            'phase_mode': 'imposed',      # 'imposed': DFT class vectors, the score is the DBNN product
                                          # 'learned': class vectors start random and are rotated
                                          #            to orthogonality by the round's samples
            'phase_seed': 42,             # seed for the random initial vectors (None = new each call)
            'phase_learning_rate': 0.3,   # step size of the orthogonalisation
            'phase_min_weight': 0.1,      # floor on a sample's phase push (confident samples still push)
            'max_epochs': 100,            # training epochs per train() call
            'learning_rate': 0.1,         # magnitude boost gain per misclassification
            'boost_patience': 15,         # stop after this many epochs without improvement
            'orthogonality_tol': 1e-3,    # stop early once interference falls below this
        }
        if config:
            self.config.update(config)

        # Data preprocessor
        self.preprocessor = DataPreprocessor(
            missing_value_placeholder=self.config['missing_value_placeholder']
        )

        # Determine number of workers
        if self.config['n_jobs'] == -1:
            self.n_jobs = mp.cpu_count()
        else:
            self.n_jobs = min(self.config['n_jobs'], mp.cpu_count())

        # Check GPU availability
        self.gpu_available = self.config['use_gpu'] and self._check_gpu_availability()

        print(f"🔄 Parallel processing: {self.n_jobs} workers")
        if self.gpu_available:
            print("🎯 GPU acceleration: ENABLED")
        else:
            print("🎯 GPU acceleration: DISABLED")

        # FREEZE STATUS
        print(f"🔒 Likelihood freeze: {'ENABLED' if self.config['freeze_likelihoods'] else 'DISABLED'}")
        print(f"🔒 Weight freeze: {'ENABLED' if self.config['freeze_weights'] else 'DISABLED'}")

        # Global data structures - NOW SUPPORTS INCREMENTAL UPDATES
        self.global_anti_net = None
        self.binloc = None
        self.max_val = None
        self.min_val = None
        self.dmyclass = None
        self.resolution_arr = None

        # Weight structures
        self.anti_wts = None
        self.complex_weights = None
        self.class_vectors = None    # class unit vectors per feature pair (n+2, n+2, K+2, K)
        self.phase_history = []      # per-epoch orthogonality snapshots of the last train()
        self.phase_final = None      # snapshot of the kept (best-epoch) state
        self.orthogonality_distribution = None   # |corr| between all pairs of feature pairs, start and end

        # State
        self.innodes = 0
        self.outnodes = 0
        self.class_to_encoded = None
        self.encoded_to_class = None
        self.is_trained = False
        self.likelihoods_computed = False

        # Feature names for proper output
        self.feature_names = None
        self.target_name = None

        # Training history - NOW TRACKS INCREMENTAL UPDATES
        self.training_history = {
            'training_time': 0,
            'train_accuracy': 0,
            'test_accuracy': 0,
            'config': self.config.copy(),
            'incremental_updates': 0,  # NEW: Track incremental updates
            'total_training_samples': 0,  # NEW: Track total samples seen
            'initial_training_time': None,  # NEW: Track initial training
        }

        # Store normalized training features for consistent processing
        self.training_features_norm = None
        self.training_targets_encoded = None

        # Model metadata
        self.model_metadata = {
            'creation_time': time.time(),
            'version': '1.0.0',
            'data_name': 'unknown_dataset',
            'freeze_status': self.config['freeze_likelihoods'],  # NEW: Store freeze status
        }

        # Feature selection
        self.selected_features = None
        self.target_column_name = None

    def _enforce_prediction_freeze(self):
        """
        Enforce freeze during prediction/testing to ensure consistent results.
        Sets both likelihoods and weights to frozen state for prediction.
        """
        if not self.config.get('freeze_likelihoods', True):
            print("🔒 Auto-freezing likelihoods for prediction...")
            self.config['freeze_likelihoods'] = True

        if not self.config.get('freeze_weights', True):
            print("🔒 Auto-freezing weights for prediction...")
            self.config['freeze_weights'] = True

        # Clear any cached predictions to ensure fresh computation
        self._clear_prediction_cache()

    def _clear_prediction_cache(self):
        """Clear any cached prediction data to ensure fresh computations."""
        cache_attrs = ['_cached_predictions', '_last_prediction', '_prediction_cache']
        for attr in cache_attrs:
            if hasattr(self, attr):
                delattr(self, attr)

    def reset_state(self):
        """
        Reset model's internal state while preserving learned parameters.
        Clears caches and temporary state but keeps trained weights and likelihoods.
        """
        print("🔄 Resetting model internal state...")

        # Clear prediction cache
        self._clear_prediction_cache()

        # Reset any temporary computation buffers if they exist
        temp_attrs = ['_temp_bins', '_temp_probs', '_last_computation']
        for attr in temp_attrs:
            if hasattr(self, attr):
                delattr(self, attr)

        # Force garbage collection of temporary data
        import gc
        gc.collect()

        print("✅ Model internal state reset")

    def compute_likelihoods_only(self, features, targets, feature_names=None):
        """
        Compute likelihoods only without training - for initialization.
        This sets up the model architecture and computes global likelihoods
        but does not perform weight training.

        Args:
            features: Input features
            targets: Target labels
            feature_names: Names of features (optional)

        Returns:
            Normalized features
        """
        print("🔧 Computing likelihoods only (no training)...")
        start_time = time.time()

        # Store original freeze state
        original_freeze_lh, original_freeze_wt = self.get_freeze_state()

        # Temporarily unfreeze for likelihood computation
        self.set_freeze_state(freeze_likelihoods=False, freeze_weights=True)

        try:
            # Compute global likelihoods (this will initialize all structures)
            result = self.compute_global_likelihoods(features, targets, feature_names, incremental=False)

            # After computation, freeze likelihoods by default
            self.set_freeze_state(freeze_likelihoods=True, freeze_weights=original_freeze_wt)

            computation_time = time.time() - start_time
            print(f"✅ Likelihoods computed in {computation_time:.2f}s")
            print(f"📊 Total training samples: {self.training_history['total_training_samples']}")
            print(f"🔒 Likelihoods frozen: {self.config['freeze_likelihoods']}")

            return result

        except Exception as e:
            # Restore original freeze state on error
            self.set_freeze_state(freeze_likelihoods=original_freeze_lh,
                                 freeze_weights=original_freeze_wt)
            raise e

    def test_weight_effectiveness(self, X_train, y_train, num_tests=2):
        """
        Test if weights actually affect predictions by making multiple predictions
        with the same input to check consistency and weight influence.

        Args:
            X_train: Training features
            y_train: Training labels
            num_tests: Number of test iterations
        """
        print(f"\n🔬 Testing Weight Effectiveness:")

        if not self.is_trained:
            print("  ⚠️ Model not trained yet, skipping weight effectiveness test")
            return

        # Save original freeze state
        original_lh_freeze, original_wt_freeze = self.get_freeze_state()

        try:
            # Ensure model is frozen for consistent testing
            self.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)

            # Test 1: Check prediction consistency
            print(f"  Test 1: Prediction Consistency")
            predictions_list = []

            test_samples = X_train[:min(5, len(X_train))]

            for i in range(num_tests):
                # Make predictions on test samples
                preds = self.predict(test_samples)
                predictions_list.append(preds)

                if i > 0:
                    is_consistent = np.array_equal(predictions_list[i], predictions_list[i-1])
                    print(f"    Iteration {i}: Consistent with previous? {is_consistent}")

            # Test 2: Check weight norms and statistics
            if hasattr(self, 'complex_weights') and self.complex_weights is not None:
                print(f"  Test 2: Weight Statistics")
                weights = self.complex_weights

                # Calculate overall weight statistics
                total_norm = np.linalg.norm(weights)
                mean_abs = np.mean(np.abs(weights))
                std_abs = np.std(np.abs(weights))
                print(f"    Overall: norm={total_norm:.6f}, mean={mean_abs:.6f}, std={std_abs:.6f}")

                # Calculate weight norms by class
                for k in range(1, min(6, self.outnodes + 1)):
                    if k < weights.shape[4]:
                        class_weights = weights[..., k]
                        if np.any(class_weights != 0):
                            norm = np.linalg.norm(class_weights)
                            mean = np.mean(np.abs(class_weights))
                            std = np.std(np.abs(class_weights))
                            print(f"    Class {k}: norm={norm:.6f}, mean={mean:.6f}, std={std:.6f}")

            # Test 3: Verify weights are being used in prediction
            print(f"  Test 3: Weight Influence Check")

            # Get predictions with current weights
            test_samples = X_train[:min(3, len(X_train))]
            preds_with_current = self.predict(test_samples)

            # Get probabilities if available
            if hasattr(self, 'predict_proba'):
                probs = self.predict_proba(test_samples)
                max_probs = np.max(probs, axis=1)
                print(f"    Sample predictions: {preds_with_current}")
                print(f"    Confidence scores: {max_probs}")

            # Test 4: Check if weights are different from initial uniform weights
            if hasattr(self, 'anti_wts') and self.anti_wts is not None:
                uniform_weights = np.ones_like(self.anti_wts)
                weight_diff = np.linalg.norm(self.anti_wts - uniform_weights)
                print(f"  Test 4: Weight Evolution")
                print(f"    Deviation from uniform: {weight_diff:.6f}")

                if weight_diff < 1e-6:
                    print(f"    ⚠️  WARNING: Weights appear to still be uniform!")
                else:
                    print(f"    ✅ Weights have been updated from uniform")

            print(f"  ✅ Weight effectiveness test completed")

        except Exception as e:
            print(f"  ⚠️ Error in weight effectiveness test: {e}")
            import traceback
            print(f"  {traceback.format_exc()}")

        finally:
            # Restore original freeze state
            self.set_freeze_state(freeze_likelihoods=original_lh_freeze,
                                 freeze_weights=original_wt_freeze)

    def _debug_probability_calculation(self, X_train, sample_indices=None):
        """
        Debug probability calculation for specific samples to verify
        that the model is using current weights correctly.

        Args:
            X_train: Training features
            sample_indices: Indices of samples to debug (default: first few)
        """
        print(f"\n🔍 Debugging Probability Calculation:")

        if not self.is_trained:
            print("  ⚠️ Model not trained yet, skipping probability debug")
            return

        if sample_indices is None:
            sample_indices = range(min(3, len(X_train)))

        # Save original freeze state
        original_lh_freeze, original_wt_freeze = self.get_freeze_state()

        try:
            # Ensure model is frozen for consistent debugging
            self.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)

            # Preprocess features
            features_processed = self.preprocessor.transform_features(X_train)
            features_norm = self._normalize_features(features_processed)

            for idx in sample_indices:
                print(f"\n  Sample {idx}:")

                if idx >= len(features_norm):
                    print(f"    Index {idx} out of range, skipping")
                    continue

                # Get bins for this sample
                sample_data = features_norm[idx:idx+1]
                bins = self._find_closest_bins_batch(sample_data)[0]

                print(f"    Feature bins: {bins}")

                # Calculate probabilities using batch method
                probs = self._predict_proba_batch(sample_data)[0]

                print(f"    Class probabilities:")
                for k in range(1, min(6, self.outnodes + 1)):
                    if k-1 < len(probs):
                        print(f"      Class {k}: {probs[k-1]:.6f}")

                pred_class = np.argmax(probs) + 1
                confidence = probs[pred_class-1]
                print(f"    Predicted class: {pred_class}")
                print(f"    Confidence: {confidence:.6f}")

                # Check likelihood contributions
                if hasattr(self, 'global_anti_net') and self.global_anti_net is not None:
                    n_features = self.innodes
                    likelihood_sums = np.zeros(self.outnodes + 2)
                    weight_sums = np.zeros(self.outnodes + 2)

                    for i in range(n_features):
                        feature_i = i + 1
                        bin_i = bins[i] + 1

                        if sample_data[0, i] == self.config['missing_value_placeholder']:
                            continue

                        for l in range(n_features):
                            feature_l = l + 1
                            bin_l = bins[l] + 1

                            if sample_data[0, l] == self.config['missing_value_placeholder']:
                                continue

                            for k in range(1, self.outnodes + 1):
                                # Likelihood contribution
                                if self.global_anti_net[feature_i, bin_i, feature_l, bin_l, 0] > 0:
                                    likelihood = (self.global_anti_net[feature_i, bin_i, feature_l, bin_l, k] /
                                                self.global_anti_net[feature_i, bin_i, feature_l, bin_l, 0])
                                    likelihood_sums[k] += likelihood

                                # Weight contribution
                                if hasattr(self, 'anti_wts') and self.anti_wts is not None:
                                    weight_sums[k] += self.anti_wts[feature_i, bin_i, feature_l, bin_l, k]

                    print(f"    Likelihood sums:")
                    for k in range(1, min(6, self.outnodes + 1)):
                        if likelihood_sums[k] > 0:
                            print(f"      Class {k}: {likelihood_sums[k]:.6f}")

                    if np.any(weight_sums > 0):
                        print(f"    Weight sums:")
                        for k in range(1, min(6, self.outnodes + 1)):
                            if weight_sums[k] > 0:
                                print(f"      Class {k}: {weight_sums[k]:.6f}")

            print(f"  ✅ Probability calculation debug completed")

        except Exception as e:
            print(f"  ⚠️ Error in probability calculation debug: {e}")
            import traceback
            print(f"  {traceback.format_exc()}")

        finally:
            # Restore original freeze state
            self.set_freeze_state(freeze_likelihoods=original_lh_freeze,
                                 freeze_weights=original_wt_freeze)


    def _check_gpu_availability(self):
        """Check if GPU is available for acceleration"""
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def set_freeze_state(self, freeze_likelihoods=None, freeze_weights=None):
        """
        Set the freeze state for likelihood computation and weights.

        Args:
            freeze_likelihoods: Whether to freeze likelihoods
            freeze_weights: Whether to freeze weights

        Returns:
            tuple: (freeze_likelihoods, freeze_weights)
        """
        if freeze_likelihoods is not None:
            old_lh_state = self.config.get('freeze_likelihoods', True)
            self.config['freeze_likelihoods'] = freeze_likelihoods

            if old_lh_state != freeze_likelihoods:
                if freeze_likelihoods:
                    print("🔒 Likelihood freeze: ENABLED")
                else:
                    print("🔓 Likelihood freeze: DISABLED")

        if freeze_weights is not None:
            old_wt_state = self.config.get('freeze_weights', True)
            self.config['freeze_weights'] = freeze_weights

            if old_wt_state != freeze_weights:
                if freeze_weights:
                    print("🔒 Weight freeze: ENABLED")
                else:
                    print("🔓 Weight freeze: DISABLED")

        return self.config.get('freeze_likelihoods', True), self.config.get('freeze_weights', True)

    def get_freeze_state(self):
        """
        Get current freeze state.

        Returns:
            tuple: (freeze_likelihoods, freeze_weights)
        """
        return (self.config.get('freeze_likelihoods', True),
                self.config.get('freeze_weights', True))

    def unfreeze_likelihoods(self):
        """Convenience method to unfreeze likelihoods"""
        return self.set_freeze_state(freeze_likelihoods=False)

    def freeze_likelihoods(self):
        """Convenience method to freeze likelihoods"""
        return self.set_freeze_state(freeze_likelihoods=True)

    def unfreeze_weights(self):
        """Convenience method to unfreeze weights"""
        return self.set_freeze_state(freeze_weights=False)

    def freeze_weights(self):
        """Convenience method to freeze weights"""
        return self.set_freeze_state(freeze_weights=True)

    def get_freeze_state(self):
        """Get current freeze state"""
        return self.config['freeze_likelihoods'], self.config['freeze_weights']

    def _initialize_likelihood_structure(self, n_features, resol):
        """Initialize the likelihood structure if not exists"""
        if self.global_anti_net is None:
            self.global_anti_net = np.zeros(
                (n_features + 2, resol + 2, n_features + 2, resol + 2, self.outnodes + 2),
                dtype=np.float64, order='C'
            )
            print("✅ Initialized new likelihood structure")
        else:
            # Check if dimensions match
            existing_dims = self.global_anti_net.shape
            expected_dims = (n_features + 2, resol + 2, n_features + 2, resol + 2, self.outnodes + 2)

            if existing_dims != expected_dims:
                print(f"⚠️  Likelihood structure dimensions mismatch. Reinitializing...")
                print(f"   Existing: {existing_dims}, Expected: {expected_dims}")
                self.global_anti_net = np.zeros(expected_dims, dtype=np.float64, order='C')
            else:
                print("✅ Reusing the likelihood structure")

    def _fit_encoder_consistent(self):
        """Fit class encoder - CONSISTENT with preprocessor encoding"""
        if self.preprocessor.target_encoder is None:
            raise ValueError("Preprocessor target encoder not fitted")

        # USE THE SAME ENCODING AS THE PREPROCESSOR
        self.class_to_encoded = self.preprocessor.target_encoder
        self.encoded_to_class = self.preprocessor.target_decoder

        unique_classes = list(self.class_to_encoded.keys())
        self.outnodes = len(unique_classes)

        self.dmyclass = np.zeros(self.outnodes + 2, dtype=np.float64)
        self.dmyclass[0] = 0.2

        for i, original_class in enumerate(unique_classes, 1):
            self.dmyclass[i] = self.class_to_encoded[original_class]

        print(f"Encoded {self.outnodes} classes: {unique_classes}")
        print(f"Encoding mapping: {self.class_to_encoded}")

    def _normalize_features(self, features):
        """OPTIMIZED: Normalize features using vectorized operations"""
        if not isinstance(features, np.ndarray):
            features = np.array(features)

        if not hasattr(self, 'max_val') or self.max_val is None:
            raise ValueError("Model not trained. Min/max values not available.")

        n_features = self.innodes
        features_norm = np.zeros_like(features, dtype=np.float64)

        for i in range(n_features):
            feature_idx = i + 1
            feature_data = features[:, i]

            missing_mask = feature_data == self.config['missing_value_placeholder']
            feature_range = self.max_val[feature_idx] - self.min_val[feature_idx]

            if feature_range > 0:
                normalized = (feature_data - self.min_val[feature_idx]) / feature_range
                normalized = np.clip(normalized, 0, 1)
                normalized = normalized * (self.resolution_arr[feature_idx] - 1)
                normalized[missing_mask] = self.config['missing_value_placeholder']
                features_norm[:, i] = normalized
            else:
                features_norm[:, i] = self.config['missing_value_placeholder'] if np.any(missing_mask) else 0

        return features_norm

    @staticmethod
    @jit(nopython=True, parallel=True, nogil=True)
    def _compute_bins_numba(features_norm, binloc, resolution_arr, n_features, missing_value):
        """NUMBA-optimized bin computation"""
        n_samples = features_norm.shape[0]
        bins = np.zeros((n_samples, n_features), dtype=np.int32)

        for sample_idx in prange(n_samples):
            for i in range(n_features):
                value = features_norm[sample_idx, i]
                if value == missing_value:
                    bins[sample_idx, i] = 0
                    continue

                feature_idx = i + 1
                resolution_val = resolution_arr[feature_idx]
                min_dist = 2.0 * resolution_val
                best_bin = 0

                for j in range(1, resolution_val + 1):
                    dist = abs(value - binloc[feature_idx, j])
                    if dist < min_dist:
                        min_dist = dist
                        best_bin = j

                if best_bin > 0:
                    best_bin -= 1

                bins[sample_idx, i] = best_bin

        return bins

    def _find_closest_bins_batch(self, features_norm):
        """Batch-optimized bin finding using NUMBA"""
        if not hasattr(self, 'resolution_arr') or self.resolution_arr is None:
            raise ValueError("Model not properly initialized")

        n_samples, n_features = features_norm.shape

        # Use NUMBA-optimized function for CPU
        bins = self._compute_bins_numba(
            features_norm,
            self.binloc,
            self.resolution_arr,
            n_features,
            self.config['missing_value_placeholder']
        )

        return bins

    def _build_likelihoods_chunk(self, chunk_data):
        """Process a chunk of data for likelihood computation"""
        chunk_indices, features_norm, targets_encoded = chunk_data
        n_features = self.innodes
        resol = self.config['resol']

        # Initialize local anti_net for this chunk
        local_anti_net = np.zeros(
            (n_features + 2, resol + 2, n_features + 2, resol + 2, self.outnodes + 2),
            dtype=np.float64
        )

        chunk_bins = self._find_closest_bins_batch(features_norm[chunk_indices])   # one kernel call per chunk
        for pos, sample_idx in enumerate(chunk_indices):
            sample_data = features_norm[sample_idx, :]
            missing_count = np.sum(sample_data == self.config['missing_value_placeholder'])

            if missing_count >= n_features:
                continue

            bins = chunk_bins[pos]

            for i in range(n_features):
                feature_i = i + 1
                bin_i = bins[i] + 1

                if features_norm[sample_idx, i] == self.config['missing_value_placeholder']:
                    continue

                for l in range(n_features):
                    feature_l = l + 1
                    bin_l = bins[l] + 1

                    if features_norm[sample_idx, l] == self.config['missing_value_placeholder']:
                        continue

                    k_class = 1
                    while (k_class <= self.outnodes and
                           abs(targets_encoded[sample_idx] - self.dmyclass[k_class]) > self.dmyclass[0]):
                        k_class += 1

                    if k_class <= self.outnodes:
                        local_anti_net[feature_i, bin_i, feature_l, bin_l, k_class] += 1
                        local_anti_net[feature_i, bin_i, feature_l, bin_l, 0] += 1

        return local_anti_net

    def compute_likelihoods_only(self, features, targets, feature_names=None):
        """
        NEW: Compute likelihoods only without training - for initialization
        """
        print("🔧 Computing likelihoods only (no training)...")
        start_time = time.time()

        # Store original freeze state
        original_freeze_lh, original_freeze_wt = self.get_freeze_state()

        # Temporarily unfreeze for likelihood computation
        self.set_freeze_state(freeze_likelihoods=False, freeze_weights=True)

        try:
            result = self.compute_global_likelihoods(features, targets, feature_names, incremental=False)

            # Restore original freeze state
            self.set_freeze_state(freeze_likelihoods=original_freeze_lh, freeze_weights=original_freeze_wt)

            computation_time = time.time() - start_time
            print(f"✅ Likelihoods computed in {computation_time:.2f}s")
            print(f"📊 Total training samples: {self.training_history['total_training_samples']}")
            print(f"🔒 Freeze status restored: LH={original_freeze_lh}, WT={original_freeze_wt}")

            return result
        except Exception as e:
            # Restore original freeze state on error
            self.set_freeze_state(freeze_likelihoods=original_freeze_lh, freeze_weights=original_freeze_wt)
            raise e

    def compute_global_likelihoods(self, features, targets, feature_names=None, incremental=False):
        """
        ENHANCED: Compute global likelihoods with support for incremental updates
        """
        # Determine if this should be incremental based on freeze state and existing likelihoods
        should_be_incremental = incremental and self.likelihoods_computed and not self.config['freeze_likelihoods']

        if self.likelihoods_computed and self.config['freeze_likelihoods'] and not incremental:
            print("🔒 Likelihoods are FROZEN. Using existing likelihoods.")
            print("   Use --unfreeze to enable likelihood updates or incremental=True parameter")
            return self.training_features_norm

        print(f"Computing {'INCREMENTAL ' if should_be_incremental else ''}GLOBAL likelihoods...")
        start_time = time.time()

        # Original preprocessing logic
        actual_feature_names = None
        if hasattr(features, 'columns'):
            actual_feature_names = list(features.columns)
        elif feature_names is not None:
            actual_feature_names = feature_names
        elif hasattr(features, 'feature_names'):
            actual_feature_names = features.feature_names
        elif hasattr(features, 'feature_names_in_'):
            actual_feature_names = list(features.feature_names_in_)
        else:
            n_features = features.shape[1] if hasattr(features, 'shape') else len(features[0])
            actual_feature_names = [f'Feature_{i+1}' for i in range(n_features)]

        features_processed = self.preprocessor.fit_transform_features(features, actual_feature_names)
        lm = self.config.get('label_map_file')
        if lm and os.path.exists(str(lm)) and not self.preprocessor.labels_locked:
            self.preprocessor.load_label_map(lm)
            print(f"🏷️ Using saved label map {lm}")
        targets_encoded = self.preprocessor.fit_transform_targets(targets)
        self.feature_names = self.preprocessor.get_feature_names()

        n_samples, n_features = features_processed.shape
        self.innodes = n_features
        resol = self.config['resol']

        print(f"Data shape: {features_processed.shape}, Resolution: {resol}")
        print(f"✅ ACTUAL Feature names: {self.feature_names}")

        self._fit_encoder_consistent()

        # Initialize arrays for normalization (only if first time or dimensions change)
        if not should_be_incremental or self.max_val is None:
            self.max_val = np.zeros(n_features + 2, dtype=np.float64)
            self.min_val = np.zeros(n_features + 2, dtype=np.float64)
            self.resolution_arr = np.zeros(n_features + 8, dtype=np.int32)
            self.binloc = np.zeros((n_features + 2, resol + 8), dtype=np.float64)

            for i in range(n_features):
                feature_idx = i + 1
                feature_data = features_processed[:, i]
                valid_mask = feature_data != self.config['missing_value_placeholder']
                valid_data = feature_data[valid_mask]

                if len(valid_data) > 0:
                    self.max_val[feature_idx] = np.max(valid_data)
                    self.min_val[feature_idx] = np.min(valid_data)
                else:
                    self.max_val[feature_idx] = 1.0
                    self.min_val[feature_idx] = 0.0

                self.resolution_arr[feature_idx] = resol
                for j in range(1, resol + 1):
                    self.binloc[feature_idx][j] = (j - 1) * 1.0

        features_norm = self._normalize_features(features_processed)

        # Initialize or use existing likelihood structure
        self._initialize_likelihood_structure(n_features, resol)
        if not should_be_incremental:
            # a fresh count replaces the old one. Adding to it (as before) doubled every count when the
            # likelihoods were computed twice, e.g. 'Initialize Model' and then adaptive learning, and the
            # leave-one-out scoring then removed only one of an object's two counts: its own label still voted.
            self.global_anti_net[...] = 0.0

        if should_be_incremental:
            print(f"🔄 Performing INCREMENTAL update with {n_samples} new samples")
            print(f"   Previous samples: {self.training_history['total_training_samples']}")
        else:
            print(f"🔄 Building {'FROZEN ' if self.config['freeze_likelihoods'] else ''}likelihoods from {n_samples} samples...")

        # Store training data for reference
        if should_be_incremental:
            # For incremental updates, append to existing data
            if self.training_features_norm is not None:
                self.training_features_norm = np.vstack([self.training_features_norm, features_norm])
                self.training_targets_encoded = np.concatenate([self.training_targets_encoded, targets_encoded])
            else:
                self.training_features_norm = features_norm
                self.training_targets_encoded = targets_encoded
        else:
            # For fresh computation, replace data
            self.training_features_norm = features_norm
            self.training_targets_encoded = targets_encoded

        # PARALLEL PROCESSING FOR LIKELIHOOD COMPUTATION
        incremental_anti_net = np.zeros_like(self.global_anti_net) if should_be_incremental else self.global_anti_net

        # Compiled counting (one pass, every ordered pair of observed features). Replaces the per-sample
        # Python loop and the process pool, which gave the same counts far more slowly.
        target_net = incremental_anti_net if should_be_incremental else self.global_anti_net
        all_bins = self._find_closest_bins_batch(features_norm)
        true_k = self._encode_targets_to_k(targets_encoded)
        t_count = time.time()
        valid_samples = (_count_pairs_numba if len(features_norm) >= PARALLEL_MIN_SAMPLES
                         else _count_pairs_numba_serial)(target_net, np.ascontiguousarray(features_norm, dtype=np.float64),
                                           np.ascontiguousarray(all_bins), true_k.astype(np.int64),
                                           n_features, float(self.config['missing_value_placeholder']))
        print(f"🔢 Counted {valid_samples} samples in {time.time() - t_count:.2f}s")

        # Apply smoothing and update global structure
        smoothing = self.config['smoothing_factor']

        if should_be_incremental:
            # Add incremental updates to global structure
            self.global_anti_net += incremental_anti_net
            print(f"✅ Applied incremental update: {n_samples} samples added")
        else:
            # Apply smoothing to fresh computation (every real cell; padding slots stay 0)
            K = self.outnodes
            self.global_anti_net[1:n_features + 1, 1:resol + 1, 1:n_features + 1, 1:resol + 1, 1:K + 1] += smoothing
            self.global_anti_net[1:n_features + 1, 1:resol + 1, 1:n_features + 1, 1:resol + 1, 0] += smoothing * K

        # Update training history
        if should_be_incremental:
            self.training_history['incremental_updates'] += 1
            self.training_history['total_training_samples'] += n_samples
        else:
            self.training_history['total_training_samples'] = n_samples
            self.training_history['initial_training_time'] = time.time() - start_time
            self.training_history['incremental_updates'] = 0

        # Class totals for the prior: every sample with at least one observed feature, once
        observed = (features_norm != self.config['missing_value_placeholder']).any(axis=1)
        k_of = self._encode_targets_to_k(targets_encoded)
        totals = np.bincount(k_of[observed], minlength=self.outnodes + 1)[1:].astype(np.float64)
        prev = getattr(self, 'class_totals', None)
        self.class_totals = (np.asarray(prev) + totals) if (should_be_incremental and prev is not None
                                                           and len(prev) == len(totals)) else totals
        self.likelihoods_computed = True
        computation_time = time.time() - start_time

        print(f"✅ {'Incremental ' if should_be_incremental else ''}Global likelihoods computed in {computation_time:.2f}s")
        print(f"📊 Total training samples: {self.training_history['total_training_samples']}")
        print(f"📈 Incremental updates: {self.training_history['incremental_updates']}")
        print(f"🔒 Freeze status: LH={'FROZEN' if self.config['freeze_likelihoods'] else 'UNFROZEN'}, WT={'FROZEN' if self.config['freeze_weights'] else 'UNFROZEN'}")

        return self.training_features_norm

    def incremental_train(self, features, targets, feature_names=None):
        """
        INCREMENTAL TRAINING: Update likelihoods with new data while preserving existing knowledge
        Only works when freeze is disabled
        """
        if self.config['freeze_likelihoods']:
            print("❌ Cannot perform incremental training: Likelihoods are FROZEN")
            print("   Use unfreeze_likelihoods() or --unfreeze command line option")
            return None

        if not self.likelihoods_computed:
            print("⚠️  No existing likelihoods found. Performing initial training...")
            return self.compute_global_likelihoods(features, targets, feature_names, incremental=False)

        print("🔄 Starting INCREMENTAL training...")
        return self.compute_global_likelihoods(features, targets, feature_names, incremental=True)

    def _class_phases(self):
        """Evenly spaced phases theta_k = 2*pi*(k-1)/K used by the imposed (DFT) basis."""
        return np.array([2.0 * np.pi * (k - 1) / self.outnodes
                         for k in range(1, self.outnodes + 1)], dtype=np.float64)

    def _use_complex_path(self):
        return (self.config.get('use_complex_tensor', True)
                and self.config.get('orthogonalize_weights', True)
                and self.config.get('complex_prediction', True)
                and getattr(self, 'class_vectors', None) is not None
                and self.anti_wts is not None)

    def _phase_mode(self):
        return str(self.config.get('phase_mode', 'learned')).lower()

    def _dft_vectors(self):
        K = self.outnodes
        n = np.arange(K)
        return np.exp(1j * np.outer(self._class_phases(), n)) / np.sqrt(K)   # (K, K)

    def _assemble_complex_weights(self):
        """
        Scalar complex tensor kept for saving and the older visualisers:
        W[i,b_i,l,b_l,k] = |W| * exp(i * arg u_ilk[1]) (phase of the first harmonic).
        In imposed mode this is exactly |W| * exp(i theta_k). Prediction uses the
        full class vectors, not this scalar summary.
        """
        K = self.outnodes
        comp = 1 if K > 1 else 0
        ph = np.angle(self.class_vectors[:, :, :, comp])
        self.complex_weights = self.anti_wts * np.exp(1j * ph[:, None, :, None, :])

    def _ensure_class_vectors(self):
        """Older saved models carry only complex_weights: rebuild DFT vectors from their phases."""
        if getattr(self, 'class_vectors', None) is None and self.complex_weights is not None:
            K = self.outnodes
            theta = np.angle(self.complex_weights[:, 1, :, 1, :])
            n = np.arange(K)
            self.class_vectors = np.exp(1j * theta[..., None] * n) / np.sqrt(K)
            self.class_vectors[0, :] = 0
            self.class_vectors[:, 0] = 0
            self.class_vectors[:, :, 0] = 0
            self.anti_wts = np.abs(self.complex_weights)

    def initialize_orthogonal_weights(self):
        """
        Fresh weight state for a training episode (no residue from earlier rounds).
          |W| = 1 on every active cell (padding = 0)
          class vectors: 'learned' -> random unit vectors in C^K (seeded)
                         'imposed' -> DFT rows, orthogonal by construction
        """
        if not self.likelihoods_computed:
            raise ValueError("Must compute global likelihoods first!")

        resol = self.config['resol']
        n, K = self.innodes, self.outnodes
        shape = (n + 2, resol + 2, n + 2, resol + 2, K + 2)

        self.anti_wts = np.zeros(shape, dtype=np.float64)
        self.anti_wts[1:n + 1, 1:resol + 1, 1:n + 1, 1:resol + 1, 1:K + 1] = 1.0

        if not (self.config['use_complex_tensor'] and self.config['orthogonalize_weights']):
            self.complex_weights = None
            self.class_vectors = None
            print("✅ Weights reset to uniform (real path)")
            return

        self.class_vectors = np.zeros((n + 2, n + 2, K + 2, K), dtype=np.complex128)
        if self._phase_mode() == 'imposed':
            self.class_vectors[1:n + 1, 1:n + 1, 1:K + 1, :] = self._dft_vectors()
            print("🎯 Class vectors IMPOSED orthogonal (DFT rows, phases "
                  f"{[f'{p*180/np.pi:.1f}°' for p in self._class_phases()]})")
        else:
            seed = self.config.get('phase_seed', 42)
            rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
            V = rng.normal(size=(n, n, K, K)) + 1j * rng.normal(size=(n, n, K, K))
            V /= np.linalg.norm(V, axis=-1, keepdims=True)
            self.class_vectors[1:n + 1, 1:n + 1, 1:K + 1, :] = V
            print(f"🎲 Class vectors initialised RANDOM (seed={seed}); orthogonality must be learned")

        self._assemble_complex_weights()

    def _encode_targets_to_k(self, targets_encoded):
        """Map encoded target values to class slots 1..K (0 = unknown)."""
        t = np.asarray(targets_encoded, dtype=np.float64).reshape(-1)
        true_k = np.zeros(len(t), dtype=np.int64)
        unset = np.ones(len(t), dtype=bool)
        for k in range(1, self.outnodes + 1):        # first matching slot wins, as before
            m = unset & (np.abs(t - self.dmyclass[k]) <= self.dmyclass[0])
            true_k[m] = k
            unset &= ~m
        return true_k

    def _boost_epoch(self, features_norm, bins, true_k, probs, missing, gain, rate, learn, min_w):
        """One training epoch: DBNN boost of the weights (and, with learned class vectors, their rotation),
        in place on self.anti_wts / self.class_vectors. Returns the number of boosted samples.
        ct_dbnn_torch.TorchCTDBNN overrides this with a GPU version."""
        # all cores for large training sets; one core below PARALLEL_MIN_SAMPLES, where starting the threads
        # costs more than it saves (both kernels give bit-identical results)
        kernel = _boost_and_orthogonalise_numba if len(features_norm) >= PARALLEL_MIN_SAMPLES \
            else _boost_and_orthogonalise_numba_serial
        return kernel(
            self.anti_wts, self.class_vectors, features_norm, bins, true_k, probs,
            self.innodes, self.outnodes, missing, gain, rate, learn, min_w)

    def _mask_empty_classes(self, probs, logp=None):
        """A class with no training objects (its code kept by a label map, but absent from these data) is
        never predicted: its probability is set to 0 and the rest renormalised, in place."""
        try:
            counts = self.class_counts()
        except Exception:
            return probs
        empty = np.asarray(counts) <= 0
        if not empty.any() or empty.all() or probs is None or probs.shape[-1] != len(empty):
            return probs
        probs[:, empty] = 0.0
        s = probs.sum(axis=1, keepdims=True)
        keep = ~empty
        with np.errstate(invalid='ignore', divide='ignore'):
            probs[:] = np.where(s > 0, probs / np.where(s > 0, s, 1.0), keep / keep.sum())
        if logp is not None and logp.shape == probs.shape:
            logp[:, empty] = -np.inf
            m = logp[:, keep].max(axis=1, keepdims=True)
            logp[:, keep] -= m + np.log(np.exp(logp[:, keep] - m).sum(axis=1, keepdims=True))
        return probs

    def _complex_eval(self, features_norm, bins=None):
        """Probabilities plus interference ratio = |cross-talk| / (|direct| + |cross-talk|)."""
        if bins is None:
            bins = self._find_closest_bins_batch(features_norm)
        Gtab = np.ascontiguousarray(overlap_table(self.class_vectors, self.outnodes).real)
        self._last_logp = np.empty((len(features_norm), self.outnodes))
        probs, direct, cross = _complex_scores_numba(
            self.global_anti_net, self.anti_wts, Gtab, features_norm, bins,
            self.innodes, self.outnodes, float(self.config['missing_value_placeholder']),
            *self._likelihood_terms(), self._last_logp)
        self._mask_empty_classes(probs, self._last_logp)
        denom = direct.sum() + cross.sum()
        return probs, (cross.sum() / denom if denom > 0 else 0.0)

    def _abs_overlaps(self):
        n, K = self.innodes, self.outnodes
        return np.abs(overlap_table(self.class_vectors, K)[1:n + 1, 1:n + 1])   # (n, n, K, K)

    def orthogonality_index(self):
        """1 - mean |<u_j, u_k>| over feature pairs and class pairs j != k (1 = orthogonal)."""
        if getattr(self, 'class_vectors', None) is None:
            return float('nan')
        K = self.outnodes
        if K < 2:
            return 1.0
        off = ~np.eye(K, dtype=bool)
        return float(1.0 - np.mean(self._abs_overlaps()[..., off]))

    def orthogonality_error(self):
        """Kept for compatibility: 1 - orthogonality_index()."""
        return 1.0 - self.orthogonality_index()

    def interference_ratio(self, features):
        """Share of the class scores that comes from cross-class interference on these samples.
        0 means the posterior is exactly the normalised product of the pairwise probabilities."""
        fn = self._normalize_features(self.preprocessor.transform_features(features))
        return self._complex_eval(fn)[1]

    def pair_interference_matrix(self):
        """n x n matrix: mean |<u_j,u_k>| (j != k) at each feature pair (0 = orthogonal)."""
        K = self.outnodes
        off = ~np.eye(K, dtype=bool)
        return np.mean(self._abs_overlaps()[..., off], axis=-1)

    def class_overlap_matrix(self):
        """K x K matrix: mean |<u_j,u_k>| over all feature pairs (identity = orthogonal)."""
        return np.mean(self._abs_overlaps(), axis=(0, 1))

    def first_harmonic_phases(self):
        """n x n x K phases (radians) of each class vector's first component, for phase wheels."""
        n, K = self.innodes, self.outnodes
        comp = 1 if K > 1 else 0
        return np.angle(self.class_vectors[1:n + 1, 1:n + 1, 1:K + 1, comp])

    # ------------------------------------------------------------------
    # Likelihood form
    # ------------------------------------------------------------------
    def class_counts(self):
        """Training count of each class: the totals recorded when the likelihoods were counted
        (every sample with at least one observed feature), or, for older models, the diagonal cells
        of the likelihood tensor for the feature with fewest missing values."""
        tot = getattr(self, 'class_totals', None)
        if tot is not None and len(tot) == self.outnodes:
            return np.asarray(tot, dtype=np.float64)
        n, K, R = self.innodes, self.outnodes, self.config['resol']
        G = self.global_anti_net
        diag = np.array([[G[i + 1, 1:R + 1, i + 1, 1:R + 1, k].trace() for k in range(1, K + 1)]
                         for i in range(n)])
        return diag[np.argmax(diag.sum(1))]

    def _likelihood_terms(self):
        """(mode, class_norm[N+2, N+2, K+2], logprior[K]) for the scoring kernels.

        class_conditional: P(cell | k) for pair (i, l) = C_k(cell) / N_k(i, l), where N_k(i, l) is the
        number of class-k training samples with BOTH features i and l observed (the sum of that pair's
        cells). A missing feature is skipped in scoring (factor 1), so each observed pair's likelihood is
        conditional on that pair being observed. The prior N_k / N uses every training sample once."""
        K, n = self.outnodes, self.innodes
        norm = np.ones((n + 2, n + 2, K + 2))
        if str(self.config.get('likelihood_form', 'posterior')) == 'class_conditional':
            G = self.global_anti_net
            norm[:, :, 1:K + 1] = np.maximum(G[:, :, :, :, 1:K + 1].sum(axis=(1, 3)), 1e-12)
            counts = np.maximum(self.class_counts(), 1e-12)
            return 1, norm, np.log(counts / counts.sum())
        return 0, norm, np.zeros(K)

    # ------------------------------------------------------------------
    # Evidence orthogonality: are the feature pairs' contributions independent given the class?
    # ------------------------------------------------------------------
    def _unique_pairs(self):
        n = self.innodes
        return [(i, l) for i in range(n) for l in range(i, n)]

    def pair_evidence(self, features_norm, bins=None):
        """e[s, p, k] = log L_p,k(s) + log W_p,k(s) for unique pairs p = (i <= l), in the current
        likelihood form. Pairs with a missing feature contribute 0, as in scoring."""
        if bins is None:
            bins = self._find_closest_bins_batch(features_norm)
        K = self.outnodes
        pairs = self._unique_pairs()
        I = np.array([p[0] for p in pairs]); L = np.array([p[1] for p in pairs])
        bi, bl = bins[:, I] + 1, bins[:, L] + 1
        cells = self.global_anti_net[I[None, :] + 1, bi, L[None, :] + 1, bl]          # (S, P, K+2)
        mode, norm, _ = self._likelihood_terms()
        if mode == 1:
            lik = cells[..., 1:K + 1] / norm[I + 1, L + 1][None, :, 1:K + 1]
        else:
            tot = cells[..., 0:1]
            lik = np.where(tot > 0, cells[..., 1:K + 1] / np.where(tot > 0, tot, 1), 1.0 / K)
        W = self.anti_wts[I[None, :] + 1, bi, L[None, :] + 1, bl][..., 1:K + 1]
        e = np.log(np.clip(lik, 1e-300, None)) + np.log(np.clip(W, 1e-300, None))
        miss = float(self.config['missing_value_placeholder'])
        absent = (features_norm[:, I] == miss) | (features_norm[:, L] == miss)
        e[absent] = 0.0
        return e

    def evidence_orthogonality(self, features_norm, true_k, bins=None, keep_matrix=False):
        """
        Within each class c, the log-odds z_p = e_p,c - mean_k e_p,k of every unique feature pair p
        over that class's samples. Conditional independence given the class makes these vectors
        uncorrelated (orthogonal once centred). Returns mean |corr| between pairs, weighted by class
        size: overall ('R'), for pairs sharing a feature ('R_shared'), for disjoint pairs ('R_disjoint'),
        and a feature-level n x n matrix. 0 = orthogonal evidence, 1 = fully redundant.
        """
        e = self.pair_evidence(features_norm, bins)
        z = e - e.mean(axis=2, keepdims=True)
        pairs = self._unique_pairs()
        P, n, K = len(pairs), self.innodes, self.outnodes
        member = np.zeros((P, n))
        for p, (i, l) in enumerate(pairs):
            member[p, i] = 1; member[p, l] = 1
        shared = (member @ member.T) > 0
        acc = {'R': 0.0, 'R_shared': 0.0, 'R_disjoint': 0.0}
        fmat_num, fmat_den = np.zeros((n, n)), np.zeros((n, n))
        full, wsum = np.zeros((P, P)), 0
        for c in range(1, K + 1):
            idx = np.where(true_k == c)[0]
            if len(idx) < 5:
                continue
            Z = z[idx, :, c - 1]
            Z = Z - Z.mean(0)
            sd = Z.std(0)
            ok = sd > 1e-9
            C = np.zeros((P, P))
            Zs = Z[:, ok] / sd[ok]
            C[np.ix_(ok, ok)] = np.abs(Zs.T @ Zs / len(idx))
            valid = np.outer(ok, ok) & ~np.eye(P, dtype=bool)
            if not valid.any():
                continue
            w = len(idx)
            acc['R'] += w * C[valid].mean()
            sv, dv = valid & shared, valid & ~shared
            acc['R_shared'] += w * (C[sv].mean() if sv.any() else 0.0)
            acc['R_disjoint'] += w * (C[dv].mean() if dv.any() else 0.0)
            Cv = np.where(valid, C, 0.0)
            fmat_num += w * (member.T @ Cv @ member)
            fmat_den += w * (member.T @ valid.astype(float) @ member)
            full += w * C
            wsum += w
        if wsum == 0:
            return None
        out = {k: float(v / wsum) for k, v in acc.items()}
        out['feature_matrix'] = np.where(fmat_den > 0, fmat_num / np.maximum(fmat_den, 1e-12), np.nan)
        if keep_matrix:
            out['pair_matrix'] = full / wsum
        return out

    @staticmethod
    def _subsample_raw(features, targets, max_samples, seed=0):
        """Random subset (without replacement) of raw features/targets, keeping their types."""
        if len(features) <= max_samples:
            return features, targets
        sel = np.sort(np.random.RandomState(seed).choice(len(features), max_samples, replace=False))
        take = lambda a: a.iloc[sel] if hasattr(a, 'iloc') else np.asarray(a)[sel]
        return take(features), take(targets)

    def evidence_orthogonality_on(self, features, targets, max_samples=5000, seed=0):
        """evidence_orthogonality() for raw (unprocessed) features and labels, e.g. data the
        model was not trained on. Uses a random subsample of at most max_samples objects."""
        if features is None or len(features) == 0:
            return None
        features, targets = self._subsample_raw(features, targets, max_samples, seed)
        fn = self._normalize_features(self.preprocessor.transform_features(features))
        yk = self._encode_targets_to_k(self.preprocessor.transform_targets(targets))
        return self.evidence_orthogonality(fn, yk, self._find_closest_bins_batch(fn))

    def _orthogonality_subset(self, true_k, rng_seed=0):
        """A fixed, stratified subset of training samples for the per-epoch measurement."""
        cap = int(self.config.get('orthogonality_sample', 5000))
        if len(true_k) <= cap:
            return np.arange(len(true_k))
        rng = np.random.RandomState(rng_seed)
        frac = cap / len(true_k)
        idx = [rng.choice(np.where(true_k == c)[0], max(5, int(round(frac * (true_k == c).sum()))), replace=False)
               for c in np.unique(true_k) if (true_k == c).sum() >= 5]
        return np.sort(np.concatenate(idx))

    def _own_class_share(self, bins, yk):
        """Mean over unique feature pairs (i < l) of C_k / C_0 in each object's cell: the share of the
        training objects in that cell that belong to the object's own class k (0 for unknown k)."""
        n, G = self.innodes, self.global_anti_net
        rows = np.arange(len(bins))
        share = np.zeros(len(bins)); npairs = 0
        for i in range(n):
            for l in range(i + 1, n):
                c = G[i + 1, bins[:, i] + 1, l + 1, bins[:, l] + 1]
                share += c[rows, yk] / np.maximum(c[:, 0], 1e-12)
                npairs += 1
        share = share / max(npairs, 1)
        share[yk == 0] = np.nan
        return share

    def own_class_share(self, features, targets, batch=50000):
        """Per object: the share of its own class among the training objects in its feature-pair
        cells (mean over unique pairs). Near 1 = the cells belong to its class; low = shared cells."""
        out = []
        for a in range(0, len(features), batch):
            f = features.iloc[a:a + batch] if hasattr(features, 'iloc') else features[a:a + batch]
            t = targets.iloc[a:a + batch] if hasattr(targets, 'iloc') else targets[a:a + batch]
            fn = self._normalize_features(self.preprocessor.transform_features(f))
            yk = self._encode_targets_to_k(self.preprocessor.transform_targets(t))
            out.append(self._own_class_share(self._find_closest_bins_batch(fn), yk))
        return np.concatenate(out) if out else np.zeros(0)

    def contamination_report(self, features, targets, max_samples=20000, seed=0):
        """
        For each object, the share of its own class among the training objects in each of its
        feature-pair cells (mean over disjoint pairs), against whether it is classified correctly.
        Returns per-band object counts and error rates, and the confusion between classes.
        """
        features, targets = self._subsample_raw(features, targets, max_samples, seed)
        fn = self._normalize_features(self.preprocessor.transform_features(features))
        yk = self._encode_targets_to_k(self.preprocessor.transform_targets(targets))
        bins = self._find_closest_bins_batch(fn)
        pred = np.argmax(self._predict_proba_batch(fn, bins), axis=1) + 1
        K = self.outnodes
        share = self._own_class_share(bins, yk)
        ok = pred == yk
        bands = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0001)]
        rows = []
        for lo, hi in bands:
            m = (share >= lo) & (share < hi)
            rows.append({'band': f'{lo:.1f}-{min(hi, 1):.1f}', 'objects': int(m.sum()),
                         'error_rate': float(1 - ok[m].mean()) if m.any() else None})
        conf = np.zeros((K, K), dtype=int)
        for t, q in zip(yk, pred):
            if t > 0:
                conf[t - 1, q - 1] += 1
        return {'bands': rows, 'accuracy': float(ok.mean()), 'confusion': conf,
                'share_correct': float(np.nanmean(share[ok])) if ok.any() else None,
                'share_wrong': float(np.nanmean(share[~ok])) if (~ok).any() else None}

    def phase_snapshot(self, label, accuracy=None, interference=None, watch_pair=None, **extra):
        """Compact record of the orthogonality state (small enough to keep per epoch/round).
        watch_pair (0-based feature indices) also stores that pair's full K x K overlap."""
        ov = self._abs_overlaps()
        K = self.outnodes
        off = ~np.eye(K, dtype=bool)
        pair_int = np.mean(ov[..., off], axis=-1) if K > 1 else np.zeros(ov.shape[:2])
        if watch_pair is None:
            watch_pair = tuple(int(v) for v in np.unravel_index(np.argmax(pair_int), pair_int.shape))
        snap = {'label': label, 'accuracy': accuracy, 'interference': interference,
                'orthogonality': float(1.0 - pair_int.mean()) if K > 1 else 1.0,
                'class_overlap': np.mean(ov, axis=(0, 1)),
                'pair_interference': pair_int,
                'watch_pair': watch_pair,
                'watch_overlap': ov[watch_pair[0], watch_pair[1]].copy()}
        snap.update(extra)
        return snap

    def visualize_orthogonality(self, output_dir='visualizations', fmt='html', prefix=None,
                                eval_features=None, eval_targets=None):
        """Dashboard of how the feature pairs' evidence became orthogonal during the last train().
        With eval_features/eval_targets it also shows where the remaining errors come from."""
        if not self.phase_history:
            raise ValueError("No training history: train the model first.")
        prefix = prefix or self.model_metadata.get('data_name', 'model')
        path = os.path.join(output_dir, f'{prefix}_evidence_orthogonality.{"html" if fmt == "html" else "png"}')
        ol = getattr(self, 'original_labels', None) or {}     # the adaptive wrapper's codes -> names
        classes = [str(ol.get(float(k), self.encoded_to_class.get(float(k), k) if self.encoded_to_class else k))
                   for k in range(1, self.outnodes + 1)] if (ol or self.encoded_to_class) else None
        cont = self.contamination_report(eval_features, eval_targets) if eval_features is not None else None
        out = create_orthogonality_dashboard(
            self.phase_history, path, x_label='Epoch',
            title=f'{prefix}: feature-pair evidence becoming orthogonal ({self.config.get("likelihood_form")})',
            feature_names=self.feature_names, class_names=classes, distribution=self.orthogonality_distribution,
            contamination=cont, fmt=fmt)
        print(f"✅ Evidence-orthogonality visualisation saved: {out}")
        return out

    def visualize_phase_learning(self, output_dir='visualizations', fmt='html', prefix=None):
        """Dashboard of the last train() call's per-epoch orthogonality. Returns the file path."""
        if not self.phase_history:
            raise ValueError("No orthogonality history: train the model with the complex path first.")
        prefix = prefix or self.model_metadata.get('data_name', 'model')
        mode = self.training_history.get('phase_mode', self._phase_mode())
        path = os.path.join(output_dir, f'{prefix}_phase_learning_epochs.{"html" if fmt == "html" else "png"}')
        classes = [self.encoded_to_class.get(float(k), k) for k in range(1, self.outnodes + 1)] \
            if self.encoded_to_class else None
        out = create_phase_learning_dashboard(
            self.phase_history, path, x_label='Epoch',
            title=f'{prefix}: class orthogonality per training epoch ({mode})',
            feature_names=self.feature_names, class_names=classes, fmt=fmt)
        print(f"✅ Phase-learning visualisation saved: {out}")
        return out

    def _loo_eval(self, features_norm, bins, true_k):
        """Probabilities of samples that are in the likelihood counts, each with its own counts left out."""
        mode, norm, _ = self._likelihood_terms()
        Gtab = np.ascontiguousarray(overlap_table(self.class_vectors, self.outnodes).real)
        counts = np.maximum(self.class_counts(), 1e-12).astype(np.float64)
        floor = float(self.config.get('smoothing_factor', 1e-8)) or 1e-12
        self._last_logp = np.empty((len(features_norm), self.outnodes))
        return _complex_scores_loo_numba(self.global_anti_net, self.anti_wts, Gtab, features_norm, bins,
                                         np.asarray(true_k, dtype=np.int64), self.innodes, self.outnodes,
                                         float(self.config['missing_value_placeholder']), mode, norm, counts, floor,
                                         self._last_logp)

    def _train_eval(self, features_norm, bins, true_k):
        """(probabilities, interference) of the training samples. With config 'train_scoring' =
        'leave_one_out' (default) each training sample is scored with its own counts left out of the
        likelihoods: the training samples are themselves counted, and with fine bins their own counts
        would make them look correct whatever the weights, so the boosting would have nothing to correct."""
        probs, interf = self._complex_eval(features_norm, bins)
        if str(self.config.get('train_scoring', 'leave_one_out')) == 'leave_one_out':
            probs = self._loo_eval(features_norm, bins, true_k)
        return probs, interf

    def _notify_epoch(self, epoch, probs, acc, interf):
        """Optional observer (attribute epoch_observer, a callable) called with the model state after every
        training epoch, epoch 0 included: observer(model, epoch, train_probs, accuracy, interference). Used
        by ctdbnn_visuals.EpochRecorder to replay how the classes separate. Errors in it never stop training."""
        progress_tick()
        obs = getattr(self, 'epoch_observer', None)
        if obs is None:
            return
        try:
            obs(self, epoch, probs, acc, interf)
        except Exception as e:
            print(f"   ⚠️ epoch observer failed at epoch {epoch}: {e}")
            self.epoch_observer = None

    def train(self, features_train=None, targets_train=None, incremental=False):
        """
        Train the weights on THE SAMPLES PASSED IN; likelihoods stay frozen.
        Every call starts from a fresh weight state (initialize_orthogonal_weights),
        so nothing carries over from earlier adaptive rounds.

        Each epoch:
          * magnitudes: DBNN difference boosting on misclassified samples
          * class vectors ('learned' mode): rotated towards mutual orthogonality at
            the feature pairs each sample uses, weighted by its uncertainty
        Stops when the training set is classified correctly AND interference is
        below orthogonality_tol, after boost_patience epochs without progress, or
        at max_epochs. The best epoch is kept. Per-epoch snapshots go to
        self.phase_history; the kept state is self.phase_final.
        """
        if incremental:
            return self.incremental_train(features_train, targets_train)
        if not self.likelihoods_computed:
            raise ValueError("Must compute global likelihoods first!")

        start_time = time.time()

        if features_train is not None and targets_train is not None:
            features_norm = self._normalize_features(self.preprocessor.transform_features(features_train))
            targets_encoded = self.preprocessor.transform_targets(targets_train)
        else:
            if self.training_features_norm is None:
                raise ValueError("Training features not available. Call compute_global_likelihoods first.")
            features_norm = self.training_features_norm
            targets_encoded = self.training_targets_encoded

        n_samples = len(features_norm)
        mode = self._phase_mode()
        print(f"🚀 TRAINING on {n_samples} samples (fresh weights, orthogonality: {mode}, LH frozen)...")

        self.initialize_orthogonal_weights()
        true_k = self._encode_targets_to_k(targets_encoded)
        bins = self._find_closest_bins_batch(features_norm)

        if not self._use_complex_path():
            probs = self._predict_proba_batch(features_norm, bins=bins)
            acc = float(np.mean((np.argmax(probs, axis=1) + 1) == true_k))
            self.is_trained = True
            self.training_history['train_accuracy'] = acc
            self.training_history['training_time'] = time.time() - start_time
            print(f"✅ Real-path training accuracy: {acc*100:.2f}%")
            return self.training_history['training_time']

        max_epochs = int(self.config.get('max_epochs', 100))
        gain = float(self.config.get('learning_rate', 0.1))
        rate = float(self.config.get('phase_learning_rate', 0.3))
        min_w = float(self.config.get('phase_min_weight', 0.1))
        patience = int(self.config.get('boost_patience', 15))
        tol = float(self.config.get('orthogonality_tol', 1e-3))
        learn = (mode == 'learned')
        missing = float(self.config['missing_value_placeholder'])

        probs, interf = self._train_eval(features_norm, bins, true_k)
        acc = float(np.mean((np.argmax(probs, axis=1) + 1) == true_k))
        osub = self._orthogonality_subset(true_k)
        o_fn, o_y, o_b = features_norm[osub], true_k[osub], bins[osub]

        def evidence_fields():
            r = self.evidence_orthogonality(o_fn, o_y, o_b)
            if r is None:
                return {}
            return {'evidence_R': r['R'], 'evidence_R_shared': r['R_shared'],
                    'evidence_R_disjoint': r['R_disjoint'], 'evidence_feature_matrix': r['feature_matrix']}

        def pair_corr_values():
            r = self.evidence_orthogonality(o_fn, o_y, o_b, keep_matrix=True)
            if r is None:
                return None
            C = r['pair_matrix']
            return C[np.triu_indices(C.shape[0], k=1)]

        dist_start = pair_corr_values()
        self.phase_history = [self.phase_snapshot(0, acc, interf, epoch=0, **evidence_fields())]
        self._notify_epoch(0, probs, acc, interf)
        watch = self.phase_history[0]['watch_pair']      # pair that starts most overlapped
        print(f"   Epoch 0: acc={acc:.4f}  interference={interf:.4f}  "
              f"orthogonality={self.phase_history[0]['orthogonality']:.4f}")

        best = dict(acc=acc, interf=interf, epoch=0, mag=self.anti_wts.copy(),
                    vec=self.class_vectors.copy())
        stale = 0
        for epoch in range(1, max_epochs + 1):
            if acc >= 1.0 and (interf <= tol or not learn):
                break
            n_boost = self._boost_epoch(features_norm, bins, true_k, probs, missing, gain, rate, learn, min_w)
            probs, interf = self._train_eval(features_norm, bins, true_k)
            acc = float(np.mean((np.argmax(probs, axis=1) + 1) == true_k))
            snap = self.phase_snapshot(epoch, acc, interf, watch_pair=watch, epoch=epoch, **evidence_fields())
            self.phase_history.append(snap)
            self._notify_epoch(epoch, probs, acc, interf)

            # interference below 1e-9 is round-off: treat it as equal, so the kept epoch does not depend on
            # summation order (Numba threads, PyTorch, GPU)
            better = acc > best['acc'] or (acc == best['acc'] and
                                           max(interf, 1e-9) < max(best['interf'], 1e-9) * 0.99)
            if better:
                best = dict(acc=acc, interf=interf, epoch=epoch, mag=self.anti_wts.copy(),
                            vec=self.class_vectors.copy())
                stale = 0
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"   Epoch {epoch}: acc={acc:.4f}  interference={interf:.4f}  "
                      f"orthogonality={snap['orthogonality']:.4f}  (boosted {n_boost})")
            if stale >= patience:
                print(f"   ⏹ No progress for {patience} epochs")
                break
            if EPOCH_CALLBACK is not None:
                try:
                    EPOCH_CALLBACK(epoch)
                except Exception:
                    pass
            if STOP_TRAINING.is_set():
                print(f"   ⏹ Stopped by {STOP_REASON[0]} at the end of epoch {epoch} (keeping its best epoch, {best['epoch']})")
                self.stopped_by_user = True
                break

        self.anti_wts, self.class_vectors = best['mag'], best['vec']
        self._assemble_complex_weights()
        probs, interf = self._train_eval(features_norm, bins, true_k)
        acc = float(np.mean((np.argmax(probs, axis=1) + 1) == true_k))
        self.phase_final = self.phase_snapshot('final', acc, interf, watch_pair=watch, epoch=best['epoch'],
                                               **evidence_fields())
        dist_end = pair_corr_values()
        self.orthogonality_distribution = (None if dist_start is None or dist_end is None else
                                           {'start': dist_start, 'end': dist_end,
                                            'start_label': 'epoch 0', 'end_label': f'epoch {best["epoch"]}'})

        self.is_trained = True
        training_time = time.time() - start_time
        self.training_history.update({
            'training_time': training_time, 'train_accuracy': acc, 'best_epoch': best['epoch'],
            'interference_ratio': interf, 'orthogonality_index': self.orthogonality_index(),
            'phase_mode': mode, 'likelihood_form': self.config.get('likelihood_form', 'posterior'),
            'evidence_R_start': self.phase_history[0].get('evidence_R'),
            'evidence_R_end': self.phase_final.get('evidence_R')})

        print(f"✅ Training completed in {training_time:.3f}s (best epoch {best['epoch']})")
        print(f"🎯 Training accuracy: {acc*100:.2f}%"
              + (" (leave-one-out: each training object without its own counts)"
                 if str(self.config.get('train_scoring', 'leave_one_out')) == 'leave_one_out' else ""))
        r0, r1 = self.phase_history[0].get('evidence_R'), self.phase_final.get('evidence_R')
        if r0 is not None and r1 is not None:
            print(f"📐 Evidence orthogonality (mean |corr| between feature pairs within class): "
                  f"{r0:.3f} -> {r1:.3f}  (0 = conditionally independent)")
        print(f"🧭 Orthogonality index: {self.orthogonality_index():.4f}  "
              f"| interference on training samples: {interf:.4f} "
              f"({'product rule exact' if interf <= tol else 'cross-class terms remain'})")
        return training_time

    @staticmethod
    @jit(nopython=True, parallel=True, nogil=True)
    def _compute_probabilities_numba(global_anti_net, anti_wts, features_norm, bins,
                                   n_features, outnodes, missing_value, lik_mode, class_norm, logprior):
        """NUMBA-optimized probability computation (real path; same likelihood forms as the complex path)"""
        n_samples = features_norm.shape[0]
        probabilities = np.zeros((n_samples, outnodes))

        for sample_idx in prange(n_samples):
            log_probs = np.zeros(outnodes + 2)

            for i in range(n_features):
                feature_i = i + 1
                bin_i = bins[sample_idx, i] + 1

                if features_norm[sample_idx, i] == missing_value:
                    continue

                for l in range(n_features):
                    feature_l = l + 1
                    bin_l = bins[sample_idx, l] + 1

                    if features_norm[sample_idx, l] == missing_value:
                        continue

                    for k in range(1, outnodes + 1):
                        if lik_mode == 1:
                            likelihood = global_anti_net[feature_i, bin_i, feature_l, bin_l, k] / class_norm[feature_i, feature_l, k]
                        elif global_anti_net[feature_i, bin_i, feature_l, bin_l, 0] > 0:
                            likelihood = (global_anti_net[feature_i, bin_i, feature_l, bin_l, k] /
                                        global_anti_net[feature_i, bin_i, feature_l, bin_l, 0])
                        else:
                            likelihood = 1.0 / outnodes

                        weight = anti_wts[feature_i, bin_i, feature_l, bin_l, k]

                        if likelihood > 0 and weight > 0:
                            log_probs[k] += np.log(likelihood) + np.log(weight)

            for k in range(1, outnodes + 1):
                log_probs[k] += logprior[k - 1]
            max_log = np.max(log_probs[1:outnodes+1])
            total = 0.0

            for k in range(1, outnodes + 1):
                prob = np.exp(log_probs[k] - max_log)
                probabilities[sample_idx, k-1] = prob
                total += prob

            if total > 0:
                for k in range(1, outnodes + 1):
                    probabilities[sample_idx, k-1] /= total

        return probabilities

    def _predict_proba_batch(self, features_norm, bins=None):
        """Batch probability prediction. Uses the complex orthogonal path when enabled."""
        if bins is None:
            bins = self._find_closest_bins_batch(features_norm)
        self._ensure_class_vectors()
        if self._use_complex_path():
            return self._complex_eval(features_norm, bins)[0]

        # Real (magnitude-only) path, kept for use_complex_tensor=False
        probabilities = self._compute_probabilities_numba(
            self.global_anti_net,
            self.anti_wts,
            features_norm,
            bins,
            self.innodes,
            self.outnodes,
            self.config['missing_value_placeholder'],
            *self._likelihood_terms()
        )

        return self._mask_empty_classes(probabilities)

    def compute_class_probabilities(self, features_norm, sample_idx):
        """
        MAINTAINED FOR COMPATIBILITY: Enhanced probability computation
        Uses optimized batch processing internally when possible
        """
        # Handle different types of sample_idx input
        if hasattr(sample_idx, '__len__'):
            # sample_idx is an array or list of indices - use batch processing
            sample_data = features_norm[sample_idx]
            batch_probs = self._predict_proba_batch(sample_data)

            # Convert to classval format for compatibility
            classvals = []
            for prob in batch_probs:
                classval = np.ones(self.outnodes + 2)
                classval[1:self.outnodes+1] = prob
                classval[0] = 0.0
                classvals.append(classval)

            return np.array(classvals)

        else:
            # sample_idx is a single integer index
            if isinstance(sample_idx, int) and sample_idx >= 0:
                # Use batch processing for single sample for efficiency
                sample_data = features_norm[sample_idx:sample_idx+1]
                batch_probs = self._predict_proba_batch(sample_data)
                classval = np.ones(self.outnodes + 2)
                classval[1:self.outnodes+1] = batch_probs[0]
                classval[0] = 0.0
                return classval
            else:
                # Fallback to original method for edge cases
                return self._compute_class_probabilities_single(features_norm[sample_idx])

    def _compute_class_probabilities_single(self, sample_data):
        """Single sample probability computation (same path as batch prediction)"""
        probs = self._predict_proba_batch(np.asarray(sample_data, dtype=np.float64).reshape(1, -1))[0]
        classval = np.ones(self.outnodes + 2)
        classval[1:self.outnodes + 1] = probs
        classval[0] = 0.0
        return classval

    def _enforce_prediction_freeze(self):
        """Enforce freeze during prediction/testing"""
        if not self.config['freeze_weights']:
            print("🔒 Auto-freezing weights for prediction...")
            self.config['freeze_weights'] = True

        if not self.config['freeze_likelihoods']:
            print("🔒 Auto-freezing likelihoods for prediction...")
            self.config['freeze_likelihoods'] = True

    def predict_proba(self, features):
        """OPTIMIZED: Predict class probabilities using parallel processing"""
        # ENFORCE FREEZE DURING PREDICTION
        self._enforce_prediction_freeze()

        if not self.likelihoods_computed or not self.is_trained:
            raise ValueError("Model must be trained first!")

        # Preprocess features
        features_processed = self.preprocessor.transform_features(features)
        features_norm = self._normalize_features(features_processed)
        n_samples = len(features_norm)

        print(f"🔮 Predicting probabilities for {n_samples} samples...")

        # Use batch processing for large datasets
        if n_samples > 1000 and self.config['parallel_processing']:
            chunk_size = self.config.get('chunk_size', 1000)
            all_probabilities = []

            for i in range(0, n_samples, chunk_size):
                chunk_end = min(i + chunk_size, n_samples)
                chunk_features = features_norm[i:chunk_end]

                chunk_probs = self._predict_proba_batch(chunk_features)
                all_probabilities.append(chunk_probs)
                progress_tick()

            probabilities = np.vstack(all_probabilities)
        else:
            probabilities = self._predict_proba_batch(features_norm)

        return probabilities

    def predict_proba_counted(self, features, targets):
        """Class probabilities for samples that are themselves in the likelihood counts (for example the
        pool an adaptive run counted its likelihoods on), each scored with its own counts left out
        (leave-one-out). Without this, a sample's own count votes for its own class, and with fine bins
        nearly every counted sample scores as correct whatever the weights. Uses the complex path's
        product rule (exact with imposed class vectors; with learned vectors the interference terms use
        the same class vectors as predict_proba)."""
        self._enforce_prediction_freeze()
        fn = self._normalize_features(self.preprocessor.transform_features(features))
        true_k = self._encode_targets_to_k(self.preprocessor.transform_targets(targets)).astype(np.int64)
        bins = self._find_closest_bins_batch(fn)
        self._ensure_class_vectors()
        mode, norm, _ = self._likelihood_terms()
        Gtab = np.ascontiguousarray(overlap_table(self.class_vectors, self.outnodes).real)
        counts = np.maximum(self.class_counts(), 1e-12).astype(np.float64)
        floor = float(self.config.get('smoothing_factor', 1e-8)) or 1e-12
        out, logs = [], []
        for a in range(0, len(fn), 50000):
            lp = np.empty((len(fn[a:a + 50000]), self.outnodes))
            out.append(_complex_scores_loo_numba(
                self.global_anti_net, self.anti_wts, Gtab, fn[a:a + 50000], bins[a:a + 50000], true_k[a:a + 50000],
                self.innodes, self.outnodes, float(self.config['missing_value_placeholder']), mode, norm, counts, floor,
                lp))
            logs.append(lp)
        self._last_logp = np.vstack(logs) if logs else np.zeros((0, self.outnodes))
        probs = np.vstack(out) if out else np.zeros((0, self.outnodes))
        return self._mask_empty_classes(probs, self._last_logp)

    def predict_log_proba(self, features):
        """Log class probabilities. Unlike predict_proba they do not round to exactly 0 and 1, so they still
        rank objects whose probability is 1.0 to machine precision (the product over n^2 pair terms makes
        such posteriors common). Complex path only."""
        self._enforce_prediction_freeze()
        fn = self._normalize_features(self.preprocessor.transform_features(features))
        self._ensure_class_vectors()
        out = []
        for a in range(0, len(fn), 50000):
            self._complex_eval(fn[a:a + 50000])
            out.append(self._last_logp)
        return np.vstack(out) if out else np.zeros((0, self.outnodes))

    def predict_log_proba_counted(self, features, targets):
        """Log probabilities of samples in the likelihood counts, leave-one-out (see predict_proba_counted)."""
        self.predict_proba_counted(features, targets)
        return self._last_logp.copy()

    def predict_counted(self, features, targets):
        """Class labels from predict_proba_counted (leave-one-out for samples in the counts)."""
        probabilities = self.predict_proba_counted(features, targets)
        predictions_encoded = np.argmax(probabilities, axis=1) + 1
        return np.array([self.encoded_to_class.get(float(p), "Unknown") for p in predictions_encoded])

    def predict(self, features):
        """OPTIMIZED: Predict class labels using batch processing"""
        # ENFORCE FREEZE DURING PREDICTION
        self._enforce_prediction_freeze()
        probabilities = self.predict_proba(features)
        predictions_encoded = np.argmax(probabilities, axis=1) + 1

        # Convert encoded predictions back to original class labels
        predictions = []
        for pred_enc in predictions_encoded:
            original_class = self.encoded_to_class.get(float(pred_enc), "Unknown")
            predictions.append(original_class)

        max_probs = np.max(probabilities, axis=1)
        print(f"📊 Prediction confidence - Min: {np.min(max_probs):.4f}, "
              f"Max: {np.max(max_probs):.4f}, Mean: {np.mean(max_probs):.4f}")

        return np.array(predictions)

    def predict_labels(self, features):
        """Predicted classes as the original labels (strings or numbers). For a model trained by the
        adaptive wrapper, which hands the model class codes, the wrapper's label map is used."""
        pred = self.predict(features)
        m = getattr(self, 'original_labels', None)
        if m:
            return np.array([m.get(float(p), p) for p in pred], dtype=object)
        return pred

    def predict_with_confidence(self, features, top_n=3):
        """
        Predict with confidence scores and top N predictions
        Returns: (predictions, probabilities, top_predictions)
        """
        probabilities = self.predict_proba(features)
        n_samples = probabilities.shape[0]

        # Get top predictions
        top_predictions = []
        top_confidences = []

        for i in range(n_samples):
            sample_probs = probabilities[i]
            # Get indices sorted by probability (descending)
            sorted_indices = np.argsort(sample_probs)[::-1]
            # Get top N predictions
            top_n_indices = sorted_indices[:top_n]

            predictions_list = []
            confidences_list = []

            for idx in top_n_indices:
                if sample_probs[idx] > 0:  # Only include meaningful predictions
                    class_label = self.encoded_to_class.get(float(idx + 1), "Unknown")
                    predictions_list.append(class_label)
                    confidences_list.append(sample_probs[idx])

            top_predictions.append(predictions_list)
            top_confidences.append(confidences_list)

        # Get primary prediction (highest probability)
        primary_predictions = self.predict(features)

        return primary_predictions, probabilities, top_predictions, top_confidences

    def evaluate(self, features, targets):
        """Evaluate model accuracy using CONSISTENT label handling"""
        # ENFORCE FREEZE DURING EVALUATION
        self._enforce_prediction_freeze()

        # Get predictions (already in original labels)
        predictions = self.predict(features)

        # Convert targets to original labels for comparison
        targets_original = self.preprocessor.inverse_transform_targets(
            self.preprocessor.transform_targets(targets)
        )

        # FIXED: Ensure both are 1D arrays for comparison
        predictions = np.array(predictions).flatten()
        targets_original = np.array(targets_original).flatten()

        accuracy = accuracy_score(targets_original, predictions)
        self.training_history['test_accuracy'] = accuracy

        print(f"🔍 Evaluation Details:")
        print(f"   Predictions sample: {predictions[:10]}")
        print(f"   Actual targets sample: {targets_original[:10]}")
        print(f"   Match count: {np.sum(predictions == targets_original)}/{len(predictions)}")

        return accuracy

    def plot_feature_importance(self):
        """Plot feature importance using original feature names"""
        if not self.is_trained:
            print("Model not trained yet")
            return

        try:
            n_features = self.innodes
            feature_importance = np.zeros(n_features)

            for i in range(n_features):
                # Simple measure: sum of likelihoods for each feature
                feature_importance[i] = np.sum(self.global_anti_net[i+1, :, :, :, :])

            # Normalize
            feature_importance = feature_importance / np.sum(feature_importance)

            # Use original feature names if available
            if self.feature_names is not None and len(self.feature_names) == n_features:
                feature_labels = self.feature_names
            else:
                feature_labels = [f'Feature {i+1}' for i in range(n_features)]

            # Plot
            fig, ax = plt.subplots(figsize=(10, 6))
            y_pos = np.arange(len(feature_labels))

            bars = ax.barh(y_pos, feature_importance)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_labels)
            ax.set_xlabel('Importance Score')
            ax.set_title('Feature Importance (Based on Global Likelihoods)')

            # Add value annotations
            for i, bar in enumerate(bars):
                width = bar.get_width()
                ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                       f'{width:.3f}', ha='left', va='center')

            plt.tight_layout()
            plt.show()

        except Exception as e:
            print(f"Error plotting feature importance: {e}")

    def save_model(self, filepath):
        """Save the complete model state including ALL state variables"""
        model_state = {
            'config': self.config,
            'preprocessor': self.preprocessor,
            'global_anti_net': self.global_anti_net,  # Save likelihoods
            'binloc': self.binloc,
            'max_val': self.max_val,
            'min_val': self.min_val,
            'dmyclass': self.dmyclass,
            'resolution_arr': self.resolution_arr,
            'anti_wts': self.anti_wts,  # Save weights
            'complex_weights': self.complex_weights,  # Save complex weights
            'class_vectors': getattr(self, 'class_vectors', None),
            'phase_history': getattr(self, 'phase_history', None),
            'phase_final': getattr(self, 'phase_final', None),
            'orthogonality_distribution': getattr(self, 'orthogonality_distribution', None),
            'class_totals': getattr(self, 'class_totals', None),
            'original_labels': getattr(self, 'original_labels', None),
            'innodes': self.innodes,
            'outnodes': self.outnodes,
            'class_to_encoded': self.class_to_encoded,
            'encoded_to_class': self.encoded_to_class,
            'is_trained': self.is_trained,
            'likelihoods_computed': self.likelihoods_computed,
            'feature_names': self.feature_names,
            'target_name': self.target_name,
            'training_features_norm': self.training_features_norm,
            'training_targets_encoded': self.training_targets_encoded,
            'training_history': self.training_history,
            'model_metadata': self.model_metadata,
            'selected_features': self.selected_features,
            'target_column_name': self.target_column_name
        }

        save_model_file(model_state, filepath)

        # Also save hyperparameters separately for easy access
        hp_filepath = filepath.replace('.pkl', '_hp.json').replace('.bin', '_hp.json')
        with open(hp_filepath, 'w') as f:
            json.dump(self.config, f, indent=2, default=str)
        # The label map, readable and reusable (config 'label_map_file' / --label-map)
        lm_path = os.path.splitext(filepath)[0] + '_labels.json'
        if self.preprocessor is not None and self.preprocessor.target_decoder:
            self.preprocessor.save_label_map(lm_path)
            print(f"🏷️ Label map saved to {lm_path}")

        print(f"✅ Model saved to {filepath}")
        print(f"✅ Likelihoods preserved: {self.global_anti_net is not None}")
        print(f"✅ Weights preserved: {self.anti_wts is not None}")
        print(f"✅ Feature names: {self.feature_names}")

    def load_model(self, filepath):
        """Load complete model state including ALL state variables"""
        model_state = load_model_file(filepath)

        # Restore all attributes
        for key, value in model_state.items():
            setattr(self, key, value)
        self.config.setdefault('likelihood_form', 'posterior')   # models saved before this option
        self.config.setdefault('orthogonality_sample', 5000)
        for key, value in {'complex_prediction': True, 'max_epochs': 100, 'learning_rate': 0.1,
                           'boost_patience': 15, 'phase_mode': 'imposed', 'phase_seed': 42,
                           'phase_learning_rate': 0.3, 'phase_min_weight': 0.1, 'orthogonality_tol': 1e-3}.items():
            self.config.setdefault(key, value)   # models saved before learned phases were imposed
        for attr in ('class_vectors', 'phase_final', 'orthogonality_distribution', 'class_totals', 'original_labels'):
            if not hasattr(self, attr):
                setattr(self, attr, None)
        if getattr(self, 'preprocessor', None) is not None:
            if not hasattr(self.preprocessor, 'labels_locked'):        # models saved before label maps
                self.preprocessor.labels_locked = False
            if self.preprocessor.target_decoder:
                self.preprocessor.labels_locked = True                 # a loaded model never re-encodes
        if not hasattr(self, 'phase_history'):
            self.phase_history = []
        self._ensure_class_vectors()

        print(f"✅ Model loaded from {filepath}")
        print(f"📊 Model info: {self.model_metadata['data_name']}, "
              f"Trained: {self.is_trained}, Features: {self.innodes}, Classes: {self.outnodes}")
        print(f"📊 Likelihoods restored: {self.global_anti_net is not None}")
        print(f"📊 Weights restored: {self.anti_wts is not None}")
        print(f"📊 Feature names: {self.feature_names}")
        print(f"🔒 Freeze status: LH={'FROZEN' if self.config['freeze_likelihoods'] else 'UNFROZEN'}, WT={'FROZEN' if self.config['freeze_weights'] else 'UNFROZEN'}")

    def save_hyperparameters(self, filepath=None):
        """Save hyperparameters to JSON file"""
        if filepath is None:
            data_name = self.model_metadata.get('data_name', 'unknown')
            filepath = f"{data_name}_hp.json"

        with open(filepath, 'w') as f:
            json.dump(self.config, f, indent=2)

        print(f"✅ Hyperparameters saved to {filepath}")
        return filepath

    def load_hyperparameters(self, filepath):
        """Load hyperparameters from JSON file"""
        with open(filepath, 'r') as f:
            loaded_config = json.load(f)

        self.config.update(loaded_config)
        print(f"✅ Hyperparameters loaded from {filepath}")
        return self.config

    def predict_on_file(self, filepath, output_file=None, features_to_use=None, has_target=False, target_column=None):
        """
        Comprehensive prediction on file with feature selection
        USES EXACT FEATURE NAMES AND ORDERING FROM TRAINING
        """
        try:
            # Load data
            df = pd.read_csv(filepath)
            original_columns = df.columns.tolist()

            print(f"📊 Prediction file columns: {original_columns}")
            print(f"📊 Model feature names: {self.feature_names}")

            # Determine features to use - ALWAYS USE MODEL'S FEATURE NAMES IN TRAINING ORDER
            if features_to_use is None:
                features_to_use = self.feature_names  # Use exact feature names from training

            # Remove target column if specified
            if target_column and target_column in features_to_use:
                features_to_use = [f for f in features_to_use if f != target_column]

            # STRICT FEATURE MATCHING: Use exact feature names and ordering from training
            available_features = []
            missing_features = []

            for feature in features_to_use:
                if feature in df.columns:
                    available_features.append(feature)
                else:
                    missing_features.append(feature)

            if missing_features:
                print(f"❌ Missing features in prediction file: {missing_features}")
                print(f"   Available features: {df.columns.tolist()}")
                raise ValueError(f"Missing features in prediction file: {missing_features}")

            if len(available_features) != len(features_to_use):
                print(f"❌ Feature count mismatch. Expected: {len(features_to_use)}, Found: {len(available_features)}")
                raise ValueError(f"Feature count mismatch. Expected: {len(features_to_use)}, Found: {len(available_features)}")

            print(f"✅ All {len(available_features)} features matched by exact names")
            print(f"🔧 Using features in training order: {available_features}")

            # Extract features for prediction - IN EXACT TRAINING ORDER
            prediction_features = df[available_features]

            print(f"🔮 Making predictions using {len(available_features)} features")
            print(f"   Features used (in training order): {available_features}")

            # Make predictions
            primary_predictions, probabilities, top_predictions, top_confidences = self.predict_with_confidence(prediction_features, top_n=3)

            # Create results dataframe
            results_df = df.copy()

            # Add prediction columns
            results_df['Prediction'] = primary_predictions
            results_df['Confidence'] = [max(probs) for probs in probabilities]

            # Add top 3 predictions with confidences
            for i in range(3):
                pred_col = f'Top_{i+1}_Prediction'
                conf_col = f'Top_{i+1}_Confidence'

                pred_values = []
                conf_values = []

                for j in range(len(top_predictions)):
                    if i < len(top_predictions[j]):
                        pred_values.append(top_predictions[j][i])
                        conf_values.append(top_confidences[j][i])
                    else:
                        pred_values.append(None)
                        conf_values.append(None)

                results_df[pred_col] = pred_values
                results_df[conf_col] = conf_values

            # Sort by confidence (descending)
            results_df = results_df.sort_values('Confidence', ascending=False)

            # Save results
            if output_file is None:
                base_name = os.path.splitext(filepath)[0]
                output_file = f"{base_name}_predictions.csv"

            results_df.to_csv(output_file, index=False)
            print(f"✅ Predictions saved to {output_file}")
            print(f"📊 Results include: {len(available_features)} features, {len(results_df)} samples")
            print(f"🎯 Confidence range: {results_df['Confidence'].min():.3f} - {results_df['Confidence'].max():.3f}")

            return results_df

        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            print(f"🔍 Debug info:")
            print(f"   File: {filepath}")
            print(f"   Model features: {self.feature_names}")
            if 'df' in locals():
                print(f"   File columns: {df.columns.tolist()}")
            raise


# ============================================================================
# Learned-orthogonality visualisation (shared by ct_dbnn.py and adaptive_ctdbnn.py)
# ============================================================================

_VIZ_SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
_VIZ_SEQ = [[0.0, '#f4f8fd'], [0.15, '#cce3fd'], [0.35, '#84b9f3'], [0.55, '#338ced'],
            [0.75, '#1b64be'], [1.0, '#0e3d7e']]
_VIZ_TEXT, _VIZ_TEXT2, _VIZ_GRID = '#191919', '#666666', '#e6e6e6'


def create_phase_learning_dashboard(snapshots, out_path, x_label='Epoch', title=None,
                                    feature_names=None, class_names=None,
                                    accuracy_label='Training accuracy', fmt='html'):
    """
    Build a dashboard of how class orthogonality develops.

    snapshots: list of dicts from ParallelCTDBNN.phase_snapshot(): epochs of one
               train() call, or one entry per adaptive round.
    Panels:    accuracy / interference ratio / orthogonality index over x;
               class overlap |<u_j,u_k>| averaged over feature pairs;
               the full K x K overlap at the feature pair that started most overlapped;
               mean overlap at every feature pair.
    fmt:       'html' -> interactive Plotly page with a slider and Play button
               (falls back to PNG if Plotly is missing); 'png' -> static figure of
               the first and last state. Returns the path written.
    """
    if not snapshots:
        raise ValueError("No orthogonality snapshots to visualise - train with the complex path first.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    K = np.asarray(snapshots[0]['class_overlap']).shape[0]
    n = np.asarray(snapshots[0]['pair_interference']).shape[0]
    feature_names = [str(f) for f in feature_names] if feature_names is not None and len(feature_names) == n \
        else [f'F{i+1}' for i in range(n)]
    class_names = [str(c) for c in class_names] if class_names is not None and len(class_names) == K \
        else [f'Class {k+1}' for k in range(K)]
    title = title or 'Learned class orthogonality'
    xs = [str(sn['label']) for sn in snapshots]
    acc = [None if sn.get('accuracy') is None else float(sn['accuracy']) for sn in snapshots]
    itf = [None if sn.get('interference') is None else float(sn['interference']) for sn in snapshots]
    orth = [float(sn['orthogonality']) for sn in snapshots]

    def pair_name(sn):
        i, l = sn['watch_pair']
        return f'{feature_names[i]} × {feature_names[l]}'

    use_plotly = fmt == 'html'
    if use_plotly:
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            print("⚠️ Plotly not installed (pip install plotly) - writing a PNG instead")
            use_plotly = False
    if not use_plotly:
        out_path = os.path.splitext(out_path)[0] + '.png'
        import matplotlib
        import matplotlib.pyplot as mplt
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', [c for _, c in _VIZ_SEQ])
        fig = mplt.figure(figsize=(16, 13))
        fig.suptitle(title, fontsize=14, color=_VIZ_TEXT)
        ax = fig.add_subplot(3, 3, (1, 3))
        x = np.arange(len(xs))
        for vals, name, col in [(acc, accuracy_label, _VIZ_SERIES[0]),
                                (itf, 'Interference ratio (0 = product rule exact)', _VIZ_SERIES[1]),
                                (orth, 'Orthogonality index (1 = orthogonal)', _VIZ_SERIES[2])]:
            v = np.array([np.nan if a is None else a for a in vals], dtype=float)
            ax.plot(x, v, color=col, lw=2, marker='o', ms=4, label=name)
        step = max(1, len(x) // 15)
        ax.set_xticks(x[::step]); ax.set_xticklabels(np.array(xs)[::step])
        ax.set_xlabel(x_label); ax.set_ylim(-0.02, 1.02); ax.grid(color=_VIZ_GRID)
        ax.legend(frameon=False, loc='center right')
        for row, sn, tag in [(1, snapshots[0], f'{x_label} {xs[0]}'), (2, snapshots[-1], f'{x_label} {xs[-1]}')]:
            for col, key, lab, ticks in [(0, 'class_overlap', 'Class overlap (all pairs)', class_names),
                                         (1, 'watch_overlap', f'Overlap at {pair_name(sn)}', class_names),
                                         (2, 'pair_interference', 'Feature-pair interference', feature_names)]:
                a = fig.add_subplot(3, 3, 3 * row + col + 1)
                im = a.imshow(np.asarray(sn[key], dtype=float), cmap=cmap, vmin=0, vmax=1)
                a.set_title(f'{lab}\n{tag}', fontsize=9)
                fs = 7 if len(ticks) <= 20 else 5
                a.set_xticks(range(len(ticks))); a.set_xticklabels(ticks, rotation=90, fontsize=fs)
                a.set_yticks(range(len(ticks))); a.set_yticklabels(ticks, fontsize=fs)
                fig.colorbar(im, ax=a, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        mplt.close(fig)
        return out_path

    out_path = os.path.splitext(out_path)[0] + '.html'
    fig = make_subplots(
        rows=2, cols=3, specs=[[{'colspan': 3}, None, None], [{}, {}, {}]],
        row_heights=[0.42, 0.58], vertical_spacing=0.14, horizontal_spacing=0.09,
        subplot_titles=(f'Accuracy and orthogonality per {x_label.lower()}',
                        'Class overlap, mean over feature pairs',
                        f'Overlap at {pair_name(snapshots[0])} (most overlapped at start)',
                        'Mean class overlap at each feature pair'))
    for vals, name, col in [(acc, accuracy_label, _VIZ_SERIES[0]),
                            (itf, 'Interference ratio', _VIZ_SERIES[1]),
                            (orth, 'Orthogonality index', _VIZ_SERIES[2])]:          # traces 0-2
        fig.add_trace(go.Scatter(x=xs, y=vals, mode='lines+markers', name=name,
                                 line=dict(color=col, width=2), marker=dict(size=8),
                                 hovertemplate=f'{x_label} %{{x}}<br>{name}: %{{y:.4f}}<extra></extra>'),
                      row=1, col=1)
    show_text = K <= 8

    def frame_traces(i):
        sn = snapshots[i]
        cur = go.Scatter(x=[xs[i]] * 3, y=[acc[i], itf[i], orth[i]], mode='markers', showlegend=False,
                         marker=dict(size=16, color='rgba(0,0,0,0)', line=dict(color=_VIZ_TEXT, width=2)),
                         hoverinfo='skip')
        out = [cur]
        for key, labels, scale, gap in [('class_overlap', class_names, True, 2),
                                        ('watch_overlap', class_names, False, 2),
                                        ('pair_interference', feature_names, False, 1)]:
            z = np.asarray(sn[key], dtype=float)
            what = pair_name(sn) + ': ' if key == 'watch_overlap' else ''
            hov = ('%{y} × %{x}: %{z:.4f}' if key == 'pair_interference'
                   else what + '%{y} vs %{x}: %{z:.4f}') + '<extra></extra>'
            out.append(go.Heatmap(z=z, x=labels, y=labels, zmin=0, zmax=1, colorscale=_VIZ_SEQ,
                                  showscale=scale, xgap=gap, ygap=gap, hovertemplate=hov,
                                  colorbar=dict(title='|⟨u_j,u_k⟩|', len=0.5, y=0.27, thickness=12),
                                  text=np.round(z, 2) if (key != 'pair_interference' and show_text) else None,
                                  texttemplate='%{text}' if (key != 'pair_interference' and show_text) else None))
        return out

    first = frame_traces(0)
    fig.add_trace(first[0], row=1, col=1)          # trace 3
    for c, tr in enumerate(first[1:], start=1):    # traces 4-6
        fig.add_trace(tr, row=2, col=c)
    fig.frames = [go.Frame(data=frame_traces(i), traces=[3, 4, 5, 6], name=xs[i]) for i in range(len(xs))]

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=_VIZ_TEXT), y=0.98),
        height=900, width=1200, paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
        font=dict(color=_VIZ_TEXT, family='system-ui, -apple-system, Segoe UI, sans-serif', size=12),
        legend=dict(orientation='h', x=0.0, y=1.02, yanchor='bottom', font=dict(color=_VIZ_TEXT2)),
        hovermode='closest', margin=dict(t=120, b=110),
        sliders=[dict(active=0, y=-0.06, x=0.0, len=1.0, pad=dict(t=30),
                      currentvalue=dict(prefix=f'{x_label}: ', font=dict(color=_VIZ_TEXT)),
                      steps=[dict(label=xs[i], method='animate',
                                  args=[[xs[i]], dict(mode='immediate', frame=dict(duration=0, redraw=True),
                                                      transition=dict(duration=0))])
                             for i in range(len(xs))])],
        updatemenus=[dict(type='buttons', showactive=False, x=1.0, y=1.09, xanchor='right', direction='left',
                          buttons=[dict(label='▶ Play', method='animate',
                                        args=[None, dict(frame=dict(duration=450, redraw=True),
                                                         fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label='❚❚ Pause', method='animate',
                                        args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=False))])])])
    fig.update_xaxes(gridcolor=_VIZ_GRID, linecolor='#bbbbbb', title_text=x_label, row=1, col=1)
    fig.update_yaxes(gridcolor=_VIZ_GRID, range=[-0.03, 1.03], row=1, col=1)
    for c in (1, 2, 3):
        fig.update_yaxes(autorange='reversed', row=2, col=c)
    if n > 12 or max(len(f) for f in feature_names) > 10:
        # too many / too long to label legibly: names stay in the hover
        fig.update_xaxes(showticklabels=False, title_text='feature j (hover for names)', row=2, col=3)
        fig.update_yaxes(showticklabels=False, title_text='feature i', row=2, col=3)
    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color=_VIZ_TEXT)

    rows = ''.join(f'<tr><td>{xs[i]}</td><td>{"" if acc[i] is None else f"{acc[i]:.4f}"}</td>'
                   f'<td>{"" if itf[i] is None else f"{itf[i]:.4f}"}</td><td>{orth[i]:.4f}</td></tr>'
                   for i in range(len(xs)))
    note = ('<p>Each class has a complex unit vector u<sub>k</sub> at every feature pair. '
            'When the vectors are mutually orthogonal, the overlap matrices become the identity, the '
            'interference ratio reaches 0, and the posterior is exactly the normalised product of the '
            'pairwise probabilities. Use the slider or Play to step through the '
            f'{x_label.lower()}s.</p>')
    table = (f'<details><summary>Data table</summary><table><tr><th>{x_label}</th><th>{accuracy_label}</th>'
             f'<th>Interference ratio</th><th>Orthogonality index</th></tr>{rows}</table></details>')
    body = fig.to_html(include_plotlyjs=True, full_html=False, auto_play=False)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('<!DOCTYPE html><html><head><meta charset="utf-8"><title>' + title + '</title>'
                '<style>body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;'
                'background:#fff;margin:24px;max-width:1220px}p{color:#666;line-height:1.5;max-width:900px}'
                'table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid #e6e6e6;'
                'padding:4px 12px;text-align:right}summary{cursor:pointer;margin:12px 0}</style></head><body>'
                + note + body + table + '</body></html>')
    return out_path


def create_orthogonality_dashboard(snapshots, out_path, x_label='Epoch', title=None, feature_names=None,
                                   class_names=None, distribution=None, contamination=None,
                                   accuracy_label='Training accuracy', fmt='html'):
    """
    How DBNN boosting makes the feature pairs' evidence orthogonal (conditionally independent).

    snapshots:     per-epoch (one train() call) or per-round snapshots carrying evidence_R,
                   evidence_R_shared, evidence_R_disjoint and evidence_feature_matrix.
    distribution:  ParallelCTDBNN.orthogonality_distribution: |corr| between every two feature
                   pairs (class-averaged) at the start and the end of training.
    contamination: ParallelCTDBNN.contamination_report(): error rate against the share of the
                   object's own class in its feature-pair cells, and the confusion matrix.
    fmt:           'html' (interactive, slider and Play) or 'png'. Returns the path written.
    """
    snaps = [sn for sn in snapshots if sn.get('evidence_R') is not None]
    if not snaps:
        raise ValueError("No evidence-orthogonality measurements: train the model first.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n = np.asarray(snaps[0]['evidence_feature_matrix']).shape[0]
    feature_names = [str(f) for f in feature_names] if feature_names is not None and len(feature_names) == n \
        else [f'F{i+1}' for i in range(n)]
    title = title or 'Evidence orthogonality'
    xs = [str(sn['label']) for sn in snaps]
    R = [sn['evidence_R'] for sn in snaps]
    Rs = [sn['evidence_R_shared'] for sn in snaps]
    Rd = [sn['evidence_R_disjoint'] for sn in snaps]
    acc = [None if sn.get('accuracy') is None else float(sn['accuracy']) for sn in snaps]
    Rpool = [sn.get('evidence_R_pool') for sn in snaps]
    has_pool = any(v is not None for v in Rpool)
    vmax = float(np.nanmax([np.nanmax(np.asarray(sn['evidence_feature_matrix'], dtype=float)) for sn in snaps]))
    vmax = max(0.05, min(1.0, np.ceil(vmax * 10) / 10))
    K = None if contamination is None else contamination['confusion'].shape[0]
    cls = [str(c) for c in class_names] if (class_names is not None and K and len(class_names) == K) \
        else [f'Class {k+1}' for k in range(K or 0)]

    if fmt != 'html':
        out_path = os.path.splitext(out_path)[0] + '.png'
        import matplotlib
        import matplotlib.pyplot as mplt
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', [c for _, c in _VIZ_SEQ])
        rows = 3 if contamination is not None else 2
        fig = mplt.figure(figsize=(16, 5 * rows))
        fig.suptitle(title, fontsize=14, color=_VIZ_TEXT)
        ax = fig.add_subplot(rows, 3, (1, 3))
        x = np.arange(len(xs))
        for vals, name, col, ls in [(R, 'All feature pairs', _VIZ_SERIES[0], '-'),
                                    (Rs, 'Pairs sharing a feature', _VIZ_SERIES[1], '-'),
                                    (Rd, 'Pairs with no shared feature', _VIZ_SERIES[2], '-'),
                                    (Rpool if has_pool else [None] * len(xs), 'All pairs, pool objects', _VIZ_SERIES[0], '--'),
                                    (acc, accuracy_label, _VIZ_SERIES[3], ':')]:
            v = np.array([np.nan if a is None else a for a in vals], dtype=float)
            if np.isfinite(v).any():
                ax.plot(x, v, color=col, lw=2, ls=ls, marker='o', ms=3, label=name)
        step = max(1, len(x) // 15)
        ax.set_xticks(x[::step]); ax.set_xticklabels(np.array(xs)[::step])
        ax.set_xlabel(x_label); ax.set_ylabel('Mean |correlation| between pairs (0 = orthogonal)')
        ax.set_ylim(0, 1.02); ax.grid(color=_VIZ_GRID); ax.legend(frameon=False, ncol=3, fontsize=9)
        for pos, sn, tag in [(4, snaps[0], f'{x_label} {xs[0]}'), (5, snaps[-1], f'{x_label} {xs[-1]}')]:
            a = fig.add_subplot(rows, 3, pos)
            im = a.imshow(np.asarray(sn['evidence_feature_matrix'], dtype=float), cmap=cmap, vmin=0, vmax=vmax)
            a.set_title(f'Evidence correlation between features\n{tag}', fontsize=10)
            a.set_xticks(range(n)); a.set_xticklabels(feature_names, rotation=90, fontsize=7)
            a.set_yticks(range(n)); a.set_yticklabels(feature_names, fontsize=7)
            fig.colorbar(im, ax=a, fraction=0.046)
        if distribution is not None:
            a = fig.add_subplot(rows, 3, 6)
            binsx = np.linspace(0, 1, 41)
            for key, col in [('start', _VIZ_SERIES[1]), ('end', _VIZ_SERIES[0])]:
                v = np.asarray(distribution[key])
                a.hist(v, bins=binsx, histtype='step', lw=2, color=col,
                       label=f"{distribution[key + '_label']}: mean {v.mean():.3f}")
            a.set_xlabel('|corr| between two feature pairs (within class)'); a.set_ylabel('pairs of feature pairs')
            a.set_title('All pairs of feature pairs, start vs end', fontsize=10)
            a.legend(frameon=False, fontsize=8); a.grid(color=_VIZ_GRID)
        if contamination is not None:
            a = fig.add_subplot(rows, 3, 7)
            bands = contamination['bands']
            er = [b['error_rate'] if b['error_rate'] is not None else 0 for b in bands]
            a.bar([b['band'] for b in bands], er, color=_VIZ_SERIES[0])
            for i, b in enumerate(bands):
                a.text(i, er[i] + 0.02, f"{b['objects']:,}", ha='center', fontsize=8, color=_VIZ_TEXT2)
            a.set_ylim(0, 1.05); a.set_xlabel("Own class's share of the object's feature-pair cells")
            a.set_ylabel('Error rate'); a.set_title('Errors come from cells shared with other classes', fontsize=10)
            a = fig.add_subplot(rows, 3, 8)
            cm = contamination['confusion'].astype(float)
            a.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap=cmap, vmin=0, vmax=1)
            for i in range(K):
                for j in range(K):
                    a.text(j, i, int(cm[i, j]), ha='center', va='center', fontsize=7,
                           color='white' if cm[i, j] / max(cm[i].sum(), 1) > 0.5 else _VIZ_TEXT)
            a.set_xticks(range(K)); a.set_xticklabels(cls, rotation=30, fontsize=8)
            a.set_yticks(range(K)); a.set_yticklabels(cls, fontsize=8)
            a.set_xlabel('predicted'); a.set_ylabel('true'); a.set_title('Confusion', fontsize=10)
        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        mplt.close(fig)
        return out_path

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    out_path = os.path.splitext(out_path)[0] + '.html'
    rows = 3 if contamination is not None else 2
    specs = [[{'colspan': 2}, None], [{}, {}]] + ([[{}, {}]] if rows == 3 else [])
    titles = [f'Correlation between feature pairs\' evidence within each class, per {x_label.lower()}',
              'Evidence correlation between features (slider)',
              ('Correlation between every two feature pairs, start vs end' if distribution is not None else '')]
    if rows == 3:
        titles += ["Error rate against the own class's share of the object's cells", 'Confusion (row-normalised)']
    fig = make_subplots(rows=rows, cols=2, specs=specs, subplot_titles=titles,
                        vertical_spacing=0.1 if rows == 3 else 0.14, horizontal_spacing=0.12,
                        row_heights=[0.3, 0.38, 0.32] if rows == 3 else [0.42, 0.58])
    for vals, name, col, dash in [(R, 'All feature pairs', _VIZ_SERIES[0], 'solid'),
                                  (Rs, 'Pairs sharing a feature', _VIZ_SERIES[1], 'solid'),
                                  (Rd, 'Pairs with no shared feature', _VIZ_SERIES[2], 'solid'),
                                  (Rpool, 'All pairs, pool objects', _VIZ_SERIES[0], 'dash'),
                                  (acc, accuracy_label, _VIZ_SERIES[3], 'dot')]:
        if all(v is None for v in vals):
            vals = [None] * len(xs)
        fig.add_trace(go.Scatter(x=xs, y=vals, mode='lines+markers', name=name,
                                 showlegend=not all(v is None for v in vals),
                                 line=dict(color=col, width=2, dash=dash), marker=dict(size=7),
                                 hovertemplate=f'{x_label} %{{x}}<br>{name}: %{{y:.3f}}<extra></extra>'),
                      row=1, col=1)                                                   # traces 0-4

    def frame_traces(i):
        sn = snaps[i]
        cur = go.Scatter(x=[xs[i]] * 3, y=[R[i], Rs[i], Rd[i]], mode='markers', showlegend=False,
                         marker=dict(size=15, color='rgba(0,0,0,0)', line=dict(color=_VIZ_TEXT, width=2)),
                         hoverinfo='skip')
        z = np.asarray(sn['evidence_feature_matrix'], dtype=float)
        hm = go.Heatmap(z=z, x=feature_names, y=feature_names, zmin=0, zmax=vmax, colorscale=_VIZ_SEQ,
                        xgap=1, ygap=1, colorbar=dict(title='|corr|', len=0.32, y=0.5 if rows == 3 else 0.28,
                                                      thickness=12, x=0.44),
                        hovertemplate='pairs with %{y} vs pairs with %{x}: %{z:.3f}<extra></extra>')
        return [cur, hm]

    first = frame_traces(0)
    fig.add_trace(first[0], row=1, col=1)                                             # trace 5
    fig.add_trace(first[1], row=2, col=1)                                             # trace 6
    if distribution is not None:
        for key, col in [('start', _VIZ_SERIES[1]), ('end', _VIZ_SERIES[0])]:
            v = np.asarray(distribution[key])
            lab = f"{distribution[key + '_label']}: mean {v.mean():.3f}"
            fig.add_trace(go.Histogram(x=v, xbins=dict(start=0, end=1, size=0.025), name=lab, opacity=0.6,
                                       marker_color=col, legendgroup='dist',
                                       hovertemplate=f'{lab}<br>|corr| %{{x}}: %{{y}} pairs<extra></extra>'),
                          row=2, col=2)
        fig.update_layout(barmode='overlay', bargap=0.15)
        fig.update_xaxes(title_text='|corr| between two feature pairs (within class)', range=[0, 1],
                         row=2, col=2, gridcolor=_VIZ_GRID)
        fig.update_yaxes(title_text='pairs of feature pairs', row=2, col=2, gridcolor=_VIZ_GRID)
    if rows == 3:
        bands = contamination['bands']
        fig.add_trace(go.Bar(x=[b['band'] for b in bands],
                             y=[b['error_rate'] for b in bands], marker_color=_VIZ_SERIES[0], showlegend=False,
                             text=[f"{b['objects']:,} objects" for b in bands], textposition='outside',
                             hovertemplate='share %{x}: error rate %{y:.3f}<br>%{text}<extra></extra>'),
                      row=3, col=1)
        fig.update_yaxes(range=[0, 1.1], title_text='Error rate', row=3, col=1, gridcolor=_VIZ_GRID)
        fig.update_xaxes(title_text="own class's share of the object's cells", row=3, col=1)
        cm = contamination['confusion'].astype(float)
        fig.add_trace(go.Heatmap(z=cm / np.maximum(cm.sum(1, keepdims=True), 1), x=cls, y=cls, zmin=0, zmax=1,
                                 colorscale=_VIZ_SEQ, showscale=False, text=cm.astype(int), texttemplate='%{text}',
                                 xgap=2, ygap=2, hovertemplate='true %{y}, predicted %{x}: %{text}<extra></extra>'),
                      row=3, col=2)
        fig.update_yaxes(autorange='reversed', title_text='true', row=3, col=2)
        fig.update_xaxes(title_text='predicted', row=3, col=2)
    fig.frames = [go.Frame(data=frame_traces(i), traces=[5, 6], name=xs[i]) for i in range(len(xs))]
    fig.update_yaxes(autorange='reversed', row=2, col=1)
    fig.update_xaxes(gridcolor=_VIZ_GRID, title_text=x_label, row=1, col=1)
    fig.update_yaxes(gridcolor=_VIZ_GRID, range=[0, 1.02], title_text='mean |corr| (0 = orthogonal)', row=1, col=1)
    if n > 12 or max(len(f) for f in feature_names) > 10:
        fig.update_xaxes(tickangle=90, tickfont=dict(size=9), row=2, col=1)
    for ann in fig.layout.annotations:
        ann.font = dict(size=13, color=_VIZ_TEXT)
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color=_VIZ_TEXT), y=0.995, yanchor='top'),
        height=1250 if rows == 3 else 900, width=1200, paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
        font=dict(color=_VIZ_TEXT, family='system-ui, -apple-system, Segoe UI, sans-serif', size=12),
        legend=dict(orientation='h', x=0.0, y=1.03, yanchor='bottom', font=dict(color=_VIZ_TEXT2)),
        margin=dict(t=150, b=100),
        sliders=[dict(active=0, y=-0.04, x=0.0, len=1.0, pad=dict(t=20),
                      currentvalue=dict(prefix=f'{x_label}: ', font=dict(color=_VIZ_TEXT)),
                      steps=[dict(label=xs[i], method='animate',
                                  args=[[xs[i]], dict(mode='immediate', frame=dict(duration=0, redraw=True),
                                                      transition=dict(duration=0))]) for i in range(len(xs))])],
        updatemenus=[dict(type='buttons', showactive=False, x=1.0, y=1.07, xanchor='right', direction='left',
                          buttons=[dict(label='▶ Play', method='animate',
                                        args=[None, dict(frame=dict(duration=300, redraw=True),
                                                         fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label='❚❚ Pause', method='animate',
                                        args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=False))])])])
    note = ('<p><b>What is measured.</b> For every training object and every pair of features, the pair '
            'contributes weighted log-evidence log L + log W for each class. Within one class, each pair gives '
            'a vector of log-odds across that class\'s objects. If the pairs were conditionally independent '
            'given the class, these vectors would be uncorrelated, i.e. orthogonal once centred. The top '
            'panel shows the mean absolute correlation between pairs, which difference boosting drives down: '
            'raising the true class\'s weight in the cells where it loses removes the evidence that the '
            'pairs had in common for those objects.</p>'
            '<p><b>What remains.</b> Pairs sharing a feature stay more correlated by construction. Objects '
            'whose feature-pair cells are dominated by another class (bottom left) cannot be separated by '
            'any weighting of those cells; that overlap is where the remaining errors are.</p>')
    rows_html = ''.join(f'<tr><td>{xs[i]}</td><td>{R[i]:.4f}</td><td>{Rs[i]:.4f}</td><td>{Rd[i]:.4f}</td>'
                        f'<td>{"" if acc[i] is None else f"{acc[i]:.4f}"}</td></tr>' for i in range(len(xs)))
    table = (f'<details><summary>Data table</summary><table><tr><th>{x_label}</th><th>All pairs</th>'
             f'<th>Sharing a feature</th><th>No shared feature</th><th>{accuracy_label}</th></tr>{rows_html}'
             '</table></details>')
    body = fig.to_html(include_plotlyjs=True, full_html=False, auto_play=False)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('<!DOCTYPE html><html><head><meta charset="utf-8"><title>' + title + '</title>'
                '<style>body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;'
                'background:#fff;margin:24px;max-width:1220px}p{color:#555;line-height:1.5;max-width:950px}'
                'table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid #e6e6e6;'
                'padding:4px 12px;text-align:right}summary{cursor:pointer;margin:12px 0}</style></head><body>'
                + note + body + table + '</body></html>')
    return out_path


def open_in_browser(path):
    """Open a generated visualisation in the default browser."""
    open_page(path)



def _cli_visualize_phases(model, args, eval_features=None, eval_targets=None):
    """Write (and optionally open) the evidence-orthogonality and class-vector dashboards for the CLI."""
    try:
        name = model.model_metadata.get('data_name', 'model')
        opath = model.visualize_orthogonality(os.path.join(args.viz_dir, str(name)), fmt=args.viz_format,
                                              eval_features=eval_features, eval_targets=eval_targets)
        h = model.training_history
        if h.get('evidence_R_start') is not None:
            print(f"📐 Mean |corr| between feature pairs within class: "
                  f"{h['evidence_R_start']:.3f} -> {h['evidence_R_end']:.3f}")
        if args.open_viz:
            open_in_browser(opath)
        path = model.visualize_phase_learning(os.path.join(args.viz_dir, str(name)), fmt=args.viz_format)
        h = model.training_history
        print(f"🧭 Orthogonality index {h.get('orthogonality_index', float('nan')):.4f}, "
              f"interference {h.get('interference_ratio', float('nan')):.4f} ({h.get('phase_mode', '?')})")
        if args.open_viz:
            open_in_browser(path)
    except Exception as e:
        print(f"❌ Could not create phase visualisation: {e}")


def main():
    """Main function with command-line interface - ENHANCED with freeze support and initLH"""
    parser = argparse.ArgumentParser(
        description="Enhanced CT-DBNN Classifier with Incremental Learning Support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with GUI
  python ct_dbnn_enhanced.py --gui

  # Train on Iris dataset with freeze enabled (default)
  python ct_dbnn_enhanced.py --dataset iris --train

  # Train with freeze disabled for incremental learning
  python ct_dbnn_enhanced.py --dataset iris --train --unfreeze

  # Compute likelihoods only without training
  python ct_dbnn_enhanced.py --dataset iris --initLH

  # Incremental training on new data (freeze must be disabled)
  python ct_dbnn_enhanced.py --load-model model.pkl --incremental-train new_data.csv --target outcome

  # Freeze likelihoods after training
  python ct_dbnn_enhanced.py --load-model model.pkl --freeze

  # Unfreeze likelihoods for updates
  python ct_dbnn_enhanced.py --load-model model.pkl --unfreeze

  # Check freeze status
  python ct_dbnn_enhanced.py --load-model model.pkl --freeze-status

  # Original DBNN likelihood (default) + evidence-orthogonality dashboard
  python ct_dbnn.py --csv data.csv --target class --train --evaluate --visualize-orthogonality --open-viz

  # Learned class vectors + interactive dashboards
  python ct_dbnn.py --dataset iris --train --evaluate --phase-mode learned --visualize-phases --open-viz

  # Same from a CSV, static PNG, saved model
  python ct_dbnn.py --csv data.csv --target class --train --visualize-phases --viz-format png --save-model Models/data.bin

  # Compare with imposed (fixed) orthogonality
  python ct_dbnn.py --dataset iris --train --evaluate --phase-mode imposed --visualize-phases

  # Visualise the training history stored in a saved model
  python ct_dbnn.py --load-model Models/data.bin --visualize-phases
        """
    )

    # Data options
    data_group = parser.add_argument_group('Data Options')
    data_group.add_argument('--dataset', help='UCI dataset to use (name from repository or custom)')
    data_group.add_argument('--csv', help='Custom CSV file path')
    data_group.add_argument('--features', help='Comma-separated list of features to use for training/prediction')
    data_group.add_argument('--target', help='Target column name')

    # Model options
    model_group = parser.add_argument_group('Model Options')
    model_group.add_argument('--resol', type=int, default=128,
                           help='Resolution for feature discretization (default: 8)')
    model_group.add_argument('--no-complex-tensor', action='store_true',
                           help='Disable complex tensor operations')
    model_group.add_argument('--no-orthogonal-weights', action='store_true',
                           help='Disable orthogonal weight initialization')
    model_group.add_argument('--smoothing-factor', type=float, default=1e-8,
                           help='Smoothing factor for probabilities (default: 1e-8)')
    model_group.add_argument('--no-parallel', action='store_true',
                           help='Disable parallel processing')
    model_group.add_argument('--n-jobs', type=int, default=-1,
                           help='Number of parallel jobs (default: -1 for all)')

    # ORTHOGONALITY / PHASE-LEARNING OPTIONS
    phase_group = parser.add_argument_group('Orthogonality Options')
    phase_group.add_argument('--backend', choices=['numba', 'torch', 'auto'], default='numba',
                             help='numba: compiled CPU code (default); torch: PyTorch, on the GPU when present '
                                  '(ct_dbnn_torch.py); auto: torch if a GPU is found')
    phase_group.add_argument('--label-map', default=None, metavar='JSON',
                             help='Reuse a saved label map (written beside every saved model as '
                                  '<model>_labels.json) so string labels keep the same codes')
    phase_group.add_argument('--likelihood', choices=['class_conditional', 'posterior'], default='class_conditional',
                             help='class_conditional: P(cell|class) per feature pair, class prior once '
                                  '(original DBNN, default); posterior: P(class|cell) per pair')
    phase_group.add_argument('--phase-mode', choices=['learned', 'imposed'], default='imposed',
                             help='imposed: DFT class vectors, the score is the DBNN product (default); '
                                  'learned: class vectors start random and are rotated apart')
    phase_group.add_argument('--phase-seed', default='42',
                             help="Seed for the random initial class vectors, or 'none' (default: 42)")
    phase_group.add_argument('--max-epochs', type=int, default=100,
                             help='Training epochs per training call (default: 100)')
    phase_group.add_argument('--boost-gain', type=float, default=0.1,
                             help='Magnitude boost per misclassified sample (default: 0.1)')
    phase_group.add_argument('--phase-rate', type=float, default=0.3,
                             help='Orthogonalisation step size (default: 0.3)')

    viz_group = parser.add_argument_group('Visualisation Options')
    viz_group.add_argument('--visualize-phases', '--visualize-orthogonality', dest='visualize_phases',
                           action='store_true',
                           help='Write the evidence-orthogonality dashboard (feature pairs becoming '
                                'conditionally independent, and where errors remain) and the class-vector '
                                'dashboard after training (or for --load-model)')
    viz_group.add_argument('--viz-format', choices=['html', 'png'], default='html',
                           help='html = interactive Plotly page with slider; png = static figure (default: html)')
    viz_group.add_argument('--viz-dir', default='visualizations',
                           help='Folder for visualisations (default: visualizations)')
    viz_group.add_argument('--open-viz', action='store_true',
                           help='Open the visualisation in the browser when done')

    # FREEZE OPTIONS - NEW
    freeze_group = parser.add_argument_group('Freeze Options')
    freeze_group.add_argument('--freeze', action='store_true',
                            help='Freeze likelihoods and weights (prevent updates)')
    freeze_group.add_argument('--unfreeze', action='store_true',
                            help='Unfreeze likelihoods and weights (allow incremental updates)')
    freeze_group.add_argument('--freeze-status', action='store_true',
                            help='Check current freeze status')

    # Training options
    training_group = parser.add_argument_group('Training Options')
    training_group.add_argument('--train', action='store_true', help='Train model on dataset')
    training_group.add_argument('--initLH', action='store_true',
                               help='Compute likelihoods only without training (NEW)')
    training_group.add_argument('--incremental-train', help='Perform incremental training on specified file')
    training_group.add_argument('--no-split', action='store_true',
                               help='Use all data for training (no test split)')
    training_group.add_argument('--train-split', type=float, default=80,
                               help='Percentage of data to use for training (default: 80)')
    training_group.add_argument('--evaluate', action='store_true',
                               help='Evaluate model on test set (requires train/test split)')

    # Operation modes
    operation_group = parser.add_argument_group('Operation Modes')
    operation_group.add_argument('--gui', action='store_true',
                               help='Launch GUI interface')
    operation_group.add_argument('--load-model', help='Load model from file')
    operation_group.add_argument('--save-model', help='Save model to file')
    operation_group.add_argument('--save-hp', help='Save hyperparameters to JSON file')
    operation_group.add_argument('--load-hp', help='Load hyperparameters from JSON file')

    # Prediction options
    pred_group = parser.add_argument_group('Prediction Options')
    pred_group.add_argument('--predict', help='Run prediction on specified file')
    pred_group.add_argument('--has-target', action='store_true',
                          help='Input file has target column (will be ignored for prediction)')
    pred_group.add_argument('--target-col', help='Target column name in prediction file')

    # Additional options
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state for reproducibility (default: 42)')

    args = parser.parse_args()

    # FREEZE STATUS CHECK - NEW
    if args.freeze_status:
        if args.load_model:
            model = ParallelCTDBNN()
            model.load_model(args.load_model)
            lh_status, wt_status = model.get_freeze_state()
            print(f"🔒 Freeze status: LH={'FROZEN' if lh_status else 'UNFROZEN'}, WT={'FROZEN' if wt_status else 'UNFROZEN'}")
            print(f"📊 Total training samples: {model.training_history.get('total_training_samples', 0)}")
            print(f"📈 Incremental updates: {model.training_history.get('incremental_updates', 0)}")
        else:
            print("❌ Please specify --load-model to check freeze status")
        return 0

    # FREEZE/UNFREEZE COMMANDS - NEW
    if args.freeze or args.unfreeze:
        if not args.load_model:
            print("❌ Please specify --load-model to modify freeze state")
            return 1

        model = ParallelCTDBNN()
        model.load_model(args.load_model)

        if args.freeze:
            model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)
            print("✅ Likelihoods and weights frozen")
        else:
            model.set_freeze_state(freeze_likelihoods=False, freeze_weights=False)
            print("✅ Likelihoods and weights unfrozen")

        if args.save_model:
            model.save_model(args.save_model)

        return 0

    # INCREMENTAL TRAINING - NEW
    if args.incremental_train:
        if not args.load_model:
            print("❌ Please specify --load-model for incremental training")
            return 1

        if not args.target:
            print("❌ Please specify --target for incremental training")
            return 1

        model = ParallelCTDBNN()
        model.load_model(args.load_model)

        # Check freeze status
        lh_status, wt_status = model.get_freeze_state()
        if lh_status:
            print("❌ Cannot perform incremental training: Likelihoods are FROZEN")
            print("   Use --unfreeze first to enable incremental updates")
            return 1

        try:
            # Load incremental data
            df = pd.read_csv(args.incremental_train)

            if args.features:
                features_to_use = [f.strip() for f in args.features.split(',')]
                missing_features = [f for f in features_to_use if f not in df.columns]
                if missing_features:
                    print(f"❌ Missing features: {missing_features}")
                    return 1
                features = df[features_to_use]
            else:
                features_to_use = [col for col in df.columns if col != args.target]
                features = df[features_to_use]

            targets = df[args.target]

            print(f"🔄 Performing incremental training with {len(features)} new samples...")
            model.incremental_train(features, targets, features_to_use)

            # Re-train with orthogonal weights
            model.train(features, targets, incremental=False)

            if args.save_model:
                model.save_model(args.save_model)
                print(f"✅ Incrementally updated model saved to {args.save_model}")

            return 0

        except Exception as e:
            print(f"❌ Incremental training failed: {e}")
            return 1

    # GUI mode
    if args.gui:
        app = EnhancedGUI()
        app.run()
        return 0

    # Command-line mode - Prediction
    if args.predict:
        if not args.load_model:
            print("❌ Please specify --load-model for prediction")
            return 1

        model = ParallelCTDBNN()
        model.load_model(args.load_model)

        features_to_use = None
        if args.features:
            features_to_use = [f.strip() for f in args.features.split(',')]

        try:
            results_df = model.predict_on_file(
                filepath=args.predict,
                features_to_use=features_to_use,
                has_target=args.has_target,
                target_column=args.target_col
            )
            print(f"✅ Prediction completed. Results saved to: {args.predict.replace('.csv', '_predictions.csv')}")
            return 0
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            return 1

    # Command-line mode - Load existing model
    if args.load_model:
        model = ParallelCTDBNN()
        model.load_model(args.load_model)

        if args.visualize_phases:
            if model.model_metadata.get('data_name', 'unknown_dataset') == 'unknown_dataset':
                model.model_metadata['data_name'] = os.path.splitext(os.path.basename(args.load_model))[0]
            _cli_visualize_phases(model, args)

        if args.evaluate:
            if hasattr(model, 'X_test') and model.X_test is not None:
                accuracy = model.evaluate(model.X_test, model.y_test)
                print(f"Test accuracy: {accuracy:.3f}")
            else:
                print("❌ Cannot evaluate: No test data available in loaded model")

        if args.save_model:
            model.save_model(args.save_model)

        return 0

    # Training mode
    if args.dataset or args.csv:
        config = {
            'resol': args.resol,
            'use_complex_tensor': not args.no_complex_tensor,
            'orthogonalize_weights': not args.no_orthogonal_weights,
            'smoothing_factor': args.smoothing_factor,
            'parallel_processing': not args.no_parallel,
            'n_jobs': args.n_jobs,
            'freeze_likelihoods': not args.unfreeze,  # NEW: Set freeze from command line
            'phase_mode': args.phase_mode,
            'likelihood_form': args.likelihood,
            'backend': args.backend,
            'label_map_file': args.label_map,
            'phase_seed': None if str(args.phase_seed).lower() == 'none' else int(args.phase_seed),
            'max_epochs': args.max_epochs,
            'learning_rate': args.boost_gain,
            'phase_learning_rate': args.phase_rate,
            'freeze_weights': not args.unfreeze,      # NEW: Set weights freeze from command line
        }

        # Load data
        if args.dataset:
            print(f"Loading dataset: {args.dataset}")
            if args.dataset == "iris":
                data = load_iris()
            elif args.dataset == "wine":
                data = load_wine()
            elif args.dataset == "breast_cancer":
                data = load_breast_cancer()
            elif args.dataset == "diabetes":
                info = UCI_DATASETS["diabetes"]
                df = UCIDatasetLoader.download_uci_data(info)
                data = type('DiabetesData', (), {})()
                data.data = df.iloc[:, :-1].values
                data.target = df.iloc[:, -1].values
            else:
                info = UCIDatasetLoader.load_any_uci_dataset(args.dataset)
                if info:
                    df = UCIDatasetLoader.download_uci_data(info)
                    if df is not None:
                        data = type('CustomData', (), {})()
                        data.data = df.iloc[:, :-1].values
                        data.target = df.iloc[:, -1].values
                    else:
                        print(f"Could not download dataset: {args.dataset}")
                        return 1
                else:
                    print(f"Dataset {args.dataset} not found")
                    return 1

            features = data.data
            targets = data.target

        elif args.csv:
            if not args.target:
                print("Please specify --target for CSV files")
                return 1

            print(f"Loading CSV: {args.csv}")
            df = pd.read_csv(args.csv)

            if args.features:
                features_to_use = [f.strip() for f in args.features.split(',')]
                missing_features = [f for f in features_to_use if f not in df.columns]
                if missing_features:
                    print(f"❌ Missing features: {missing_features}")
                    return 1
                features = df[features_to_use].values
            else:
                features_to_use = [col for col in df.columns if col != args.target]
                features = df[features_to_use].values

            targets = df[args.target].values
            feature_names = features_to_use if args.features else [col for col in df.columns if col != args.target]

        # Handle train/test split based on arguments
        if args.no_split:
            X_train = features
            y_train = targets
            X_test = None
            y_test = None
            print("✅ Using 100% of data for training (no test split)")
            print(f"   Training samples: {len(X_train)}")
        else:
            test_size = (100 - args.train_split) / 100.0
            X_train, X_test, y_train, y_test = train_test_split(
                features, targets,
                test_size=test_size,
                random_state=args.random_state,
                stratify=targets
            )
            print(f"✅ Data split: {args.train_split}% training, {100-args.train_split}% testing")
            print(f"   Training samples: {len(X_train)}")
            print(f"   Testing samples: {len(X_test)}")

        # Initialize and train model (backend: numba, or torch via ct_dbnn_torch)
        model = make_core_model(config)

        if 'feature_names' in locals():
            model.feature_names = feature_names
            model.selected_features = feature_names
            model.target_column_name = args.target

        # NEW: Compute likelihoods only option
        if args.initLH:
            print("🔧 Computing likelihoods only (no training)...")
            model.compute_likelihoods_only(X_train, y_train, feature_names if 'feature_names' in locals() else None)

            if args.save_model:
                model.save_model(args.save_model)
                print(f"✅ Model with likelihoods saved to {args.save_model}")

            return 0

        print("Computing global likelihoods...")
        model.compute_global_likelihoods(X_train, y_train, feature_names if 'feature_names' in locals() else None)

        model.model_metadata['data_name'] = (args.dataset if args.dataset
                                             else os.path.splitext(os.path.basename(args.csv))[0])

        if args.train:
            print("Training model...")
            model.train(X_train, y_train)
            if args.visualize_phases:
                _cli_visualize_phases(model, args, X_test, y_test)

            if args.evaluate:
                if X_test is not None and y_test is not None:
                    accuracy = model.evaluate(X_test, y_test)
                    print(f"Test accuracy: {accuracy:.3f}")
                else:
                    print("❌ Cannot evaluate: No test data available (use --train-split instead of --no-split)")

        if args.save_model:
            model.save_model(args.save_model)

        if args.save_hp:
            model.save_hyperparameters(args.save_hp)

    elif args.load_hp:
        model = ParallelCTDBNN()
        model.load_hyperparameters(args.load_hp)
        print(f"Loaded hyperparameters: {model.config}")

    else:
        parser.print_help()

    return 0


if __name__ == "__main__":
    # Add ASCII art and welcome message
    print("""
    ╔═════════════════════════════════════════════════════════════╗
    ║              🧠    CT-DBNN CLASSIFIER                       ║
    ║ Complex Tensor Difference Boosting Bayesian Neural Network  ║
    ║                 author: nsp@airis4d.com                     ║
    ║  Artificial Intelligence Research and Intelligent Systems   ║
    ║                 Thelliyoor 689544, India                    ║
    ║         Complex Tensor + Parallel + Orthogonisation         ║
    ║          INCREMENTAL LEARNING + FREEZE MECHANISM            ║
    ║                 implementation: deepseek                    ║
    ╚═════════════════════════════════════════════════════════════╝
    """)

    main()

