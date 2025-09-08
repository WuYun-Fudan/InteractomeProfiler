# InteractomeProfiler

**An All-in-One Desktop Tool for Proteomics Data Analysis, Visualization, and AI-Powered Biological Interpretation.**

InteractomeProfiler is a user-friendly desktop application built with Python and PySimpleGUI, designed to streamline the analysis of proteomics data. It empowers researchers to perform dose-response and differential expression analyses, visualize results, and leverage local AI models (via Ollama) for generating insightful biological hypotheses without needing to write any code.

![Screenshot of InteractomeProfiler GUI](C:/Users/Admin/Desktop/Subjects/Proteome for DTI/InteractomeProfiler/github/screenshot.png)  
*(Tip: Take a screenshot of your application and add it here for a great first impression!)*

---

## ✨ Features

- **🧪 Dose-Response Analysis**:
  - Fit 4-parameter logistic (4PL) curves to dose-response data.
  - Automatically calculate EC50, R-squared, and other fitting parameters.
  - Generate and save high-quality plots for significant fits.
- **📊 Differential Analysis**:
  - Perform t-tests, Welch's test, or Mann-Whitney U tests.
  - Support for multiple hypothesis testing corrections (e.g., Benjamini-Hochberg).
  - Generate interactive Volcano plots to highlight significant proteins.
- **🧬 Combined Analysis**:
  - Create Venn diagrams to identify overlapping proteins between datasets.
  - Specifically label and analyze proteins of interest across different experiments.
- **🤖 AI-Powered Interpretation**:
  - Integrates with local LLMs via **Ollama** (e.g., Llama 3, Qwen2, Gemma).
  - Automatically generates structured, in-depth biological analysis reports based on experimental data.
  - Utilizes Retrieval-Augmented Generation (RAG) to enrich prompts with context from public databases.
- **🖥️ User-Friendly Interface**:
  - Simple, intuitive GUI that guides the user through the entire workflow.
  - No programming or command-line experience required.
  - Packaged as a single executable for easy distribution on Windows.

---

## 🛠️ Getting Started

### Prerequisites

- Windows 10/11
- [Ollama](https://ollama.com/) installed and running with a desired model (e.g., `ollama pull qwen2:7b`).
- A local Conda installation for building from source.

### Installation (Packaged Executable)

1.  Go to the [Releases](https://github.com/WuYun-Fudan/InteractomeProfiler/releases) page.
2.  Download the latest `InteractomeProfiler.exe`.
3.  Place the executable in a folder and run it.

### Building from Source

1.  Clone the repository:
    ```bash
    git clone https://github.com/WuYun-Fudan/InteractomeProfiler.git
    cd InteractomeProfiler
    ```
2.  Ensure the `upx` directory contains `upx.exe`. If not, download it from the [UPX GitHub releases](https://github.com/upx/upx/releases).
3.  Run the build script:
    ```bash
    build.bat
    ```
4.  The final executable will be located in the `dist` folder.

---

## 📜 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
