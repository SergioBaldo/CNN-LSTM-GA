# 🧠 CNN-LSTM-GA: A Bioinspired Multimodal CNN-LSTM network for EEG  Analysis of Patients in Coma

This repository provides the **implementation code** corresponding to the article:  

> **“A Bioinspired Multimodal CNN-LSTM Network for EEG Analysis of Patients in Coma”**  
> *Submitted to Sensors (MDPI)*  

---

## 📄 Abstract  

Electroencephalography (EEG) is widely used for the diagnosis and evaluation of neurological diseases, despite challenges from its high-dimensional and noisy temporal data, which complicate accurate brain signal classification.  

This study proposes a **multimodal deep learning model** combining **Convolutional Neural Network (CNN)** and **Long Short-Term Memory (LSTM)** layers to classify EEG signals, integrating **patient information as additional modalities**. CNN layers effectively extract spatial features and reduce EEG data dimensionality, while LSTM layers capture long-term temporal dependencies.  

A **Genetic Algorithm (GA)** is employed to perform multimodal feature selection and optimize the CNN-LSTM hyperparameters. The model was applied to **outcome classification in comatose patients**, showing improved performance compared to unimodal and non-optimized approaches.  

Experimental results demonstrate that **multimodal integration and GA optimization** significantly enhance accuracy, robustness, and generalization, highlighting the model’s potential for broader EEG-based clinical decision support.  

---

## ⚙️ Overview  

This repository contains the **source code implementation** for the CNN-LSTM-GA architecture described in the paper.  
Due to **ethical and privacy constraints**, the **EEG data used in this research cannot be shared**, as they contain sensitive health information from human subjects.  

###🧩 Repository Structure  

```text
├── LICENSE                   # Project license  
├── README.md                 # Project documentation  
├── .env                      # Environment configuration (optional variables)  
├── environment.yml           # Conda environment and dependencies  
│  
├── callback.py               # Training callbacks and monitoring functions  
├── database.py               # Data loading, preprocessing, and management  
├── ga_functions.py           # Core functions for Genetic Algorithm operators  
├── genetic_search.py         # GA-based feature selection and hyperparameter optimization  
├── neural_network.py         # CNN-LSTM model architecture definition  
├── wrapper.py                # Wrapper integrating GA search and CNN-LSTM training pipeline  
├── mainGA.ipynb              # Jupyter notebook example for running the GA and testing the model  
│  
└── requirements.txt          # (optional) Python dependencies list if using pip  
---

## 🚫 Data Availability  

The EEG data used in this study were obtained from **real comatose patients** under **strict medical and ethical confidentiality protocols**.  
Therefore, the dataset **cannot be publicly released**.  

Researchers are encouraged to adapt this code to their own EEG datasets or use synthetic data for testing and benchmarking.  

---

## 📚 Citation  

If you use this code or build upon it, please cite our paper:  

> **Sérgio Baldo Júnior, Murillo G. Carneiro, João L. M. Barbosa, Liang Zhao, João-Batista Destro-Filho, Marcos Campos, and Renato Tinós.**  
> *“A Bioinspired Multimodal CNN-LSTM Network for EEG Analysis of Patients in Coma.”*  
> Submitted to *Sensors (MDPI)*, 2025.  

---

## 👥 Authors  

- **Sérgio Baldo Júnior**  
- **Murillo G. Carneiro**  
- **João L. M. Barbosa**  
- **Liang Zhao**  
- **João-Batista Destro-Filho**  
- **Marcos Campos**  
- **Renato Tinós**  

---

## 🧾 License  

This repository is made available for **academic and research purposes only**.  
Commercial use, redistribution, or release of the original dataset is **not permitted**.  

---


