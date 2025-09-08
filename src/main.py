# -*- coding: utf-8 -*-
"""
Main entry point for the InteractomeProfiler application.
Initializes the environment and launches the GUI.

@author: WuYun
Created on Sat Jun 28 15:07:04 2025
"""

import sys
import os
import traceback
import logging
import ctypes

# --- Path Setup ---
# This is crucial for PyInstaller to find modules in the 'src' directory.
# It ensures that 'from gui import ...' and 'from analyzer import ...' work correctly.
# If running as a frozen executable, the path is already set by the bootloader.
# If running in a development environment, we add the 'src' directory to the path.
if not getattr(sys, 'frozen', False):
    # This ensures that when running 'python src/main.py', the 'src' directory
    # is in the path, allowing imports like 'from gui import ...'.
    application_path = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, application_path)

def setup_logging(base_path):
    """Sets up a log file for catching critical errors."""
    log_dir = os.path.join(base_path, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "InteractomeProfiler_error.log")
    
    # Configure logging
    logging.basicConfig(
        filename=log_file_path,
        level=logging.ERROR,
        format='%(asctime)s - %(levelname)s - %(module)s - %(message)s',
        filemode='a'
    )
    return log_file_path

def main():
    """Main function to run the application."""
    # Determine the base path for logging (project root)
    if getattr(sys, 'frozen', False):
        # In a packaged app, the base path is the directory of the executable.
        base_path = os.path.dirname(sys.executable)
    else:
        # In development, the base path is the project root (parent of 'src').
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
    log_file = setup_logging(base_path)

    try:
        logging.error("===== Application Started =====")

        # Environment variables for MKL to prevent conflicts, especially in packaged apps.
        os.environ['MKL_THREADING_LAYER'] = 'GNU'
        
        # Import the main GUI class AFTER setting up the path
        from gui import InteractomeProfiler
        
        app = InteractomeProfiler()
        app.run()
        
        logging.error("===== Application Closed Gracefully =====")

    except Exception as e:
        # Log the full exception and traceback
        error_msg = f"A critical error occurred:\n\n{traceback.format_exc()}"
        logging.error(error_msg)
        
        # Display a user-friendly error message
        ctypes.windll.user32.MessageBoxW(
            0,
            f"A critical error occurred. The application must close.\n\nPlease check the log file for details:\n{log_file}",
            "InteractomeProfiler - Critical Error",
            0x10  # MB_ICONERROR
        )
        sys.exit(1)

if __name__ == "__main__":
    main()