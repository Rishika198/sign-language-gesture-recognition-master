"""
Root forwarder to sign-language-gesture-recognition-master/app.py
"""
import os
import sys

TARGET_APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sign-language-gesture-recognition-master", "app.py")

if __name__ == '__main__':
    from streamlit.runtime import exists
    if not exists():
        import streamlit.web.cli as stcli
        sys.argv = ["streamlit", "run", TARGET_APP] + sys.argv[1:]
        sys.exit(stcli.main())
    else:
        # If run directly via streamlit run app.py
        import runpy
        runpy.run_path(TARGET_APP, run_name='__main__')
