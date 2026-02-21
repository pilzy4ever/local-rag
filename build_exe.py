
import PyInstaller.__main__
import os
import shutil

def build():
    print("Starting Build Process...")
    
    # Clean old builds
    for folder in ['build', 'dist']:
        if os.path.exists(folder):
            shutil.rmtree(folder)

    PyInstaller.__main__.run([
        'launcher.py',
        '--onefile',
        '--name=WarpRAG',
        '--icon=NONE', # You can add an .ico file path here later
        '--add-data=web_ui;web_ui', # Include the frontend
        '--add-data=config.yaml;.',   # Include default config
        '--hidden-import=uvicorn.logging',
        '--hidden-import=uvicorn.loops',
        '--hidden-import=uvicorn.loops.auto',
        '--hidden-import=uvicorn.protocols',
        '--hidden-import=uvicorn.protocols.http',
        '--hidden-import=uvicorn.protocols.http.auto',
        '--hidden-import=uvicorn.protocols.websockets',
        '--hidden-import=uvicorn.protocols.websockets.auto',
        '--hidden-import=fastapi',
    ])

    print("
✅ Build Complete! Your EXE is in the 'dist' folder.")

if __name__ == "__main__":
    build()
