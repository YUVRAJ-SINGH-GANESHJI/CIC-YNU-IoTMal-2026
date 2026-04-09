# CIC-YNU-IoTMal 2026: A Comprehensive Multilayer Dataset for Static and Dynamic Analysis of IoT Malware Behavior

This repository contains the **CIC-YNU-IoTMal 2026** dataset and its corresponding dynamic analysis sandbox used to capture IoT malware behavior across multiple architectures.

**Authors:** Sajjad Dadkhah, Ogobuchi Daniel Okey, Sebin Abraham Maret, Yen-Wu Lo, Amir Firouzi, Ryu Kuki, Takayuki Sasaki, Katsunari Yoshioka, Tao Ben, Seiichi Ozawa, Ali A. Ghorbani.

---

## 1. Dataset Overview

The dataset provides extensive static and dynamic analysis data for IoT malware across four CPU architectures: **ARM, MIPS, MIPSEL, and x86**. 

### Data Types Available (Per Architecture)
For each architecture, the captured data includes:
- **PCAP**: Network communication patterns.
- **SAR**: System resource usage (CPU, memory, I/O).
- **STRACE**: System call traces.

### File Formats
- **CSV Format**: Processed CSV files ready for preprocessing to train malware detection models.
- **Parquet Format**: Condensed equivalent of the CSVs. Due to the massive volume of strace data, loading strace.csv may result in memory errors. It is highly recommended to use the provided Parquet files and process them using the pyarrow.parquet engine.

### Supplementary Information (supplementary/)
- combined.csv: A high-level summary of the dataset containing malware type, counts, architecture, and data type distribution.
- description.xlsx: Feature descriptions and reference origins.
- Reading_parquet_strace.py: Example Python script demonstrating how to read large strace.parquet files efficiently.

---

## 2. Dynamic Analysis Sandbox (CIC-YNU-IoTMal-Sandbox-main/)

The repository also includes the custom sandbox used to execute the malware samples and generate the dataset. The sandbox relies on **QEMU** virtual machines matching the IoT binary's architecture.

### Architecture
- **sandbox-manager**: A FastAPI orchestration service backed by MongoDB. Manages the task queue, distributes tasks to workers, and aggregates analysis results.
- **sandbox-worker**: Architecture-agnostic QEMU analysis node. Boots the exact VM image (from ARM, MIPS, MIPSEL, or x86), executes the sample, runs strace, sar, and 	shark, and returns a .zip file of logs.

### Analysis Pipeline (Two-Phase Execution)
1. **Execution**: Boot VM -> Configure network -> Execute malware with monitoring -> Shut down.
2. **Exfiltration**: Reboot VM -> Exfiltrate written .log and .out files to the worker -> Shut down. 

### Captured Artefacts per Task
- strace.log: Full syscall trace.
- sar.out: System resource usage sampled every second.
- 
etwork.pcap: Raw network traffic from the active TAP interface.
- qemu.log: Console output of the QEMU engine.

### ⚠️ Network Isolation Warning ⚠️
By design, QEMU VMs **have live internet access** bridged directly to the container to capture real C2 beacons, DNS lookups, and downloads. 

- Malware **can reach the public internet** and scan other sandbox containers.
- **Precaution**: Only run the sandbox in a strict, isolated research environment (VLAN or air-gapped). 
- To block internet access, set ALLOW_VM_INTERNET=false in the .env settings. The worker will implement iptables drop rules to prevent public networking.

---

## Citation

If you use this tool or the dataset in your work, please cite:

> S. Dadkhah, O. D. Okey, S. A. Maret, Y. Lo, A. Firouzia, R. Kuki, T. Sasaki, K. Yoshioka, T. Ban, S. Ozawa, A. A. Ghorbani, "CIC-YNU-IoTMal: A Comprehensive Multilayer Dataset for Static and Dynamic Analysis of IoT Malware Behavior," submitted to *Expert Systems with Applications*, 2026.

Dataset page: https://www.unb.ca/cic/datasets/ynu-iot-2026.html

## Download the Dataset

You can download the entire dataset directly from Kaggle (no need to download individual files):

**Kaggle:** https://www.kaggle.com/datasets/yuvrajsingh333/cic-ynu-iotmal-dataset-2026

All other folders are ignored in this repository. Only this README.md is provided for reference.
