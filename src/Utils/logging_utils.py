"""
GENERATED WITH DEEPSEEK
Logging utility module for setting up configured loggers with file and colored console output.

This module provides a factory function to create loggers with:
1. File output with detailed formatting
2. Colored console output for better visual distinction
3. Configurable log levels for different outputs
4. Prevention of duplicate log messages
"""

import logging
import sys
from typing import Optional, Dict, Any

# ============================================================================
# COLORS AND FORMATTER CLASSES
# ============================================================================

class ColoredFormatter(logging.Formatter):
    """
    Custom formatter that adds ANSI color codes to log messages for terminal output.

    Colors are assigned based on log level:
    - DEBUG: Cyan (light blue) - for detailed debugging information
    - INFO: White - for general information messages
    - WARNING: Yellow - for warnings that don't stop execution
    - ERROR: Red - for errors that affect functionality
    - CRITICAL: Red background - for severe errors that may crash the program

    ANSI escape codes:
    - \033[Xm where X is the color code
    - \033[0m resets to default terminal color
    """

    # ANSI color codes for different log levels
    COLORS: Dict[str, str] = {
        'DEBUG': '\033[36m',      # Cyan - 36 is the ANSI code for cyan text
        'INFO': '\033[37m',       # White - 32 is the ANSI code for white text
        'WARNING': '\033[33m',    # Yellow - 33 is the ANSI code for yellow text
        'ERROR': '\033[31m',      # Red - 31 is the ANSI code for red text
        'CRITICAL': '\033[41m',   # Red background with white text - 41 is background red
    }
    RESET: str = '\033[0m'  # ANSI code to reset to default terminal colors

    def __init__(self, fmt: Optional[str] = None, datefmt: Optional[str] = None):
        """
        Initialize the colored formatter.

        Args:
            fmt: Format string for the log message
            datefmt: Format string for the timestamp
        """
        # Use default format if none provided
        if fmt is None:
            fmt = '%(levelname)s: %(message)s'
        super().__init__(fmt, datefmt)

    def format(self, record: logging.LogRecord) -> str:
        """
        Format the log record and add color codes for terminal output.

        Args:
            record: The log record to format

        Returns:
            Formatted log message with color codes
        """
        # First, get the formatted message using parent class method
        message = super().format(record)

        # Add color codes if this log level has a defined color
        if record.levelname in self.COLORS:
            message = f"{self.COLORS[record.levelname]}{message}{self.RESET}"

        return message


class DetailedFormatter(logging.Formatter):
    """
    Detailed formatter for file output with timestamp, logger name, and log level.

    This provides comprehensive information for debugging and auditing purposes.
    """
    def __init__(self):
        # Define a detailed format including timestamp, logger name, level, and message
        detailed_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        date_format = '%Y-%m-%d %H:%M:%S'
        super().__init__(fmt=detailed_format, datefmt=date_format)


# ============================================================================
# LOGGER FACTORY FUNCTION
# ============================================================================

def setup_colored_logger(
    name: str = __name__,
    log_file: str = "training.log",
    file_level: int = logging.DEBUG,
    console_level: int = logging.INFO,
    enable_file_logging: bool = True,
    enable_console_logging: bool = True,
    propagate: bool = False
) -> logging.Logger:
    """
    Create and configure a logger with colored console output and file logging.

    This function sets up a logger with two handlers:
    1. FileHandler: Writes detailed logs to a file (DEBUG level by default)
    2. StreamHandler: Outputs colored logs to console (INFO level by default)

    Args:
        name: Name of the logger (usually __name__ of the calling module)
        log_file: Path to the log file
        file_level: Logging level for file output (e.g., logging.DEBUG, logging.INFO)
        console_level: Logging level for console output
        enable_file_logging: Whether to enable file logging
        enable_console_logging: Whether to enable console logging
        propagate: Whether log messages should propagate to parent loggers

    Returns:
        Configured logger instance ready to use

    Example:
        >>> logger = setup_colored_logger(__name__, "training.log")
        >>> logger.info("Training started")
        >>> logger.debug("Detailed debug information")
    """

    # Create logger with specified name
    logger = logging.getLogger(name)

    # Set the base logging level to the most verbose of the two handlers
    logger.setLevel(min(file_level, console_level))

    # Clear any existing handlers to avoid duplicate messages
    # This is important when calling this function multiple times
    logger.handlers.clear()

    # ========================================================================
    # FILE HANDLER CONFIGURATION
    # ========================================================================
    if enable_file_logging:
        try:
            # Create file handler that writes to specified log file
            file_handler = logging.FileHandler(log_file, mode='a')  # 'a' for append mode
            file_handler.setLevel(file_level)

            # Use detailed formatter for file output (no colors in files)
            file_handler.setFormatter(DetailedFormatter())

            # Add file handler to logger
            logger.addHandler(file_handler)

            # Log successful file handler creation at DEBUG level
            logger.debug(f"File logging enabled: {log_file} (level: {logging.getLevelName(file_level)})")
        except (PermissionError, FileNotFoundError) as e:
            # If file logging fails, log to console about it
            print(f"Warning: Could not set up file logging to {log_file}: {e}")

    # ========================================================================
    # CONSOLE HANDLER CONFIGURATION
    # ========================================================================
    if enable_console_logging:
        # Create console handler that writes to stdout
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_level)

        # Use colored formatter for console output
        console_handler.setFormatter(ColoredFormatter())

        # Add console handler to logger
        logger.addHandler(console_handler)

        # Log successful console handler creation
        logger.debug(f"Console logging enabled (level: {logging.getLevelName(console_level)})")

    # ========================================================================
    # FINAL CONFIGURATION
    # ========================================================================
    # Control propagation to parent loggers
    # Setting to False prevents log messages from being handled by root logger
    # This avoids duplicate messages when multiple loggers are configured
    logger.propagate = propagate

    return logger


def get_simple_logger(name: str = __name__, log_file: str = "", level: int = logging.INFO) -> logging.Logger:
    """
    Get a simple pre-configured colored logger for quick use.

    This is a convenience wrapper around setup_colored_logger with defaults
    suitable for most scripts and modules.

    Args:
        name: Name of the logger
        level: Logging level for console output

    Returns:
        Simple colored logger
    """
    if(log_file == ""):
        log_file=f"{name.replace('.', '_')}.log"  # Create log file based on module name
    return setup_colored_logger(
        name=name,
        log_file=log_file,
        file_level=logging.DEBUG,
        console_level=level,
        enable_file_logging=True,
        enable_console_logging=True
    )


# ============================================================================
# MODULE-LEVEL LOGGER FOR TESTING/DEBUGGING THIS UTILITY
# ============================================================================
if __name__ == "__main__":
    # Test the logger when this module is run directly
    test_logger = setup_colored_logger(
        name="logging_utils_test",
        log_file="test_logging.log",
        file_level=logging.DEBUG,
        console_level=logging.DEBUG
    )

    test_logger.debug("Debug message - detailed information for developers")
    test_logger.info("Info message - general information about program execution")
    test_logger.warning("Warning message - something unexpected but not critical")
    test_logger.error("Error message - something went wrong")
    test_logger.critical("Critical message - severe error that may stop execution")

    print("\n✓ Logging utility test completed successfully!")
    print("Check 'test_logging.log' for detailed file output.")
