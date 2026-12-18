"""Module execution entry point for PysioViz.

Enables running the application via:
    uv run -m pysioviz -p <path_to_raw_session_data> \
        --pipeline-dir <path_to_hermes_gait_analysis_data> \
        --hwaccel [cuda, d3d12va, qsv, ...] \
        --target-height 720
"""

from pysioviz.main import main

if __name__ == '__main__':
    main()
