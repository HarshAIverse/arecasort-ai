import os
import tempfile

def save_uploaded_file(uploaded_file):
    """
    Saves a Streamlit uploaded file or bytes to a temporary location, or returns path if already a string.
    """
    if isinstance(uploaded_file, str) and os.path.exists(uploaded_file):
        return uploaded_file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        if hasattr(uploaded_file, "getbuffer"):
            temp_file.write(uploaded_file.getbuffer())
        elif hasattr(uploaded_file, "read"):
            temp_file.write(uploaded_file.read())
        elif isinstance(uploaded_file, (bytes, bytearray)):
            temp_file.write(uploaded_file)
        return temp_file.name