import streamlit as st
import cv2, os, pickle
import numpy as np
from facenet_pytorch import InceptionResnetV1, MTCNN
from datetime import datetime
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image

# --- Page Configuration ---
st.set_page_config(page_title="FaceVerify", layout="wide")

# --- CUSTOM CSS: Permanent Dark Theme ---
st.markdown("""
    <style>
    /* Global Background */
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111111 !important;
        border-right: 1px solid #333333;
    }
    
    .sidebar-brand {
        color: #6366F1;
        font-weight: 700;
        font-size: 24px;
        padding: 10px 0px;
    }

    /* Dashboard Cards */
    div[data-testid="column"] {
        background-color: #161616;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
        border: 1px solid #222222;
        margin-bottom: 20px;
    }

    /* Typography */
    h1, h2, h3, p, span, label {
        color: #EEEEEE !important;
    }

    /* Buttons */
    .stButton>button {
        background-color: #6366F1;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 500;
        width: 100%;
        transition: 0.3s;
    }
    
    .stButton>button:hover {
        background-color: #4F46E5;
        border: none;
        color: white;
    }

    /* Tables & Dataframes */
    .stDataFrame, .stTable {
        background-color: #161616;
        border-radius: 10px;
    }
    
    /* Input Fields */
    .stTextInput>div>div>input {
        background-color: #222222;
        color: white;
        border: 1px solid #444444;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Logic & Models ---
@st.cache_resource 
def load_models():
    return MTCNN(), InceptionResnetV1(pretrained='vggface2').eval()

mtcnn, model = load_models()

def get_embeddings():
    if os.path.exists("embeddings/face_embeddings.pkl"):
        return pickle.load(open("embeddings/face_embeddings.pkl", "rb"))
    return [], []

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown('<p class="sidebar-brand">FaceVerify</p>', unsafe_allow_html=True)
    page = st.radio("MAIN MENU", ["Attendance", "Registration", "Attendance Log", "Settings"], label_visibility="collapsed")
    
   

# ------------------ PAGE: ATTENDANCE ------------------
if page == "Attendance":
    st.title("Camera Overview")
    col1, col2 = st.columns([2, 1], gap="large")
    
    with col1:
        st.subheader("Live Scanner")
        run = st.toggle("Activate Camera Feed")
        FRAME_WINDOW = st.image([])
        
        if run:
            data, labels = get_embeddings()
            cap = cv2.VideoCapture(0)
            while run:
                ret, frame = cap.read()
                if not ret: break
                
                faces, probs = mtcnn.detect(frame)
                detected_names = []
                
                if faces is not None and len(data) > 0:
                    for i, box in enumerate(faces):
                        x1, y1, x2, y2 = [int(b) for b in box]
                        
                        # Extract face region and get embedding
                        face_crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
                        if face_crop.size > 0:
                            # Convert to PIL Image and get face tensor
                            face_img = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                            face_pil = Image.fromarray(face_img)
                            face_tensor = mtcnn(face_pil)
                            
                            if face_tensor is not None:
                                face_tensor = face_tensor.unsqueeze(0)
                                emb = model(face_tensor).detach().numpy()
                                sims = cosine_similarity(emb, data)
                                idx = np.argmax(sims)
                                
                                if sims[0][idx] > 0.6:
                                    name = labels[idx]
                                    color = (0, 255, 0)
                                    detected_names.append(name)
                                else:
                                    name = "Unknown"
                                    color = (0, 0, 255)
                                
                                # Draw bounding box
                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                # Draw name label
                                cv2.rectangle(frame, (x1, y1-30), (x2, y1), color, -1)
                                cv2.putText(frame, name, (x1+5, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    # Log attendance for all detected recognized faces
                    if detected_names:
                        path = "attendance/attendance.csv"
                        os.makedirs("attendance", exist_ok=True)
                        if not os.path.exists(path):
                            pd.DataFrame(columns=["Name", "Time"]).to_csv(path, index=False)
                        df = pd.read_csv(path)
                        now = datetime.now().strftime("%H:%M:%S")
                        for name in detected_names:
                            if name not in df["Name"].values:
                                df.loc[len(df)] = [name, now]
                        df.to_csv(path, index=False)
                
                FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()

    with col2:
        st.subheader("Daily Insights")
        path = "attendance/attendance.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            count = len(df)
        else:
            count = 0
        st.metric("Total Present Today", count)
        
        st.write("### Recent Activity")
        if os.path.exists(path):
            st.table(pd.read_csv(path).tail(5))
        else:
            st.info("No records for today yet.")

# ------------------ PAGE: REGISTRATION ------------------
elif page == "Registration":
    st.title("User Registration")
    col1, col2 = st.columns(2, gap="medium")
    
    with col1:
        st.subheader("Face Capture")
        name = st.text_input("Enter Full Name")
        if st.button("Capture & Encode"):
            if name:
                cap = cv2.VideoCapture(0)
                ret, frame = cap.read()
                if ret:
                    os.makedirs(f"dataset/{name}", exist_ok=True)
                    cv2.imwrite(f"dataset/{name}/{name}.jpg", frame)
                    with st.spinner("Processing facial features..."):
                        os.system("python encode_faces.py")
                    st.success(f"Successfully registered {name}!")
                cap.release()
            else:
                st.warning("Please provide a name before capturing.")

    with col2:
        st.subheader("Guidelines")
        st.write("1. Position your face in the center of the frame.")
        st.write("2. Ensure the area is well-lit.")
        st.write("3. Remove glasses or hats for better accuracy.")

# ------------------ PAGE: ATTENDANCE LOG ------------------
elif page == "Attendance Log":
    st.title("Historical Logs")
    path = "attendance/attendance.csv"
    
    if os.path.exists(path):
        df = pd.read_csv(path)
        st.dataframe(df, use_container_width=True)
        if st.button("Clear All Attendance Data"):
            os.remove(path)
            st.rerun()
    else:
        st.warning("No attendance data found in the records.")

# ------------------ PAGE: SETTINGS ------------------
elif page == "Settings":
    st.title("System Settings")
    
    with st.container():
        st.subheader("Recognition Threshold")
        st.slider("Matching Sensitivity", 0.1, 1.0, 0.6, help="Higher values require a more exact match.")
        
        st.subheader("Hardware Configuration")
        st.selectbox("Primary Camera Source", ["Integrated Webcam", "USB Camera 1", "IP Camera Stream"])
        
        st.divider()
        if st.button("Force Re-sync Database"):
            os.system("python encode_faces.py")
            st.success("Database synchronized.")