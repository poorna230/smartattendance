📸 Smart Attendance System (Streamlit Web App)
An AI-powered attendance tracking system that features a modern web dashboard built with Streamlit. This application uses real-time face recognition to automate the process of logging attendance, making it ideal for classrooms or offices.

✨ Key Features
Web Dashboard: Clean, browser-based UI for monitoring attendance.

Live Recognition: Side-by-side view of the camera feed and identified individuals.

Dynamic Database: Automatic detection of new users added to the dataset folder.

Efficiency: Uses optimized facial embeddings for near-instant recognition.

📁 Repository Overview
app.py: The Streamlit application that handles the UI and camera logic.

encode_faces.py: Processes your images into a numerical format the AI understands.

requirements.txt: Contains all necessary libraries including streamlit, opencv-python, and face-recognition.

⚙️ Setup & Installation
Clone the Repository

Bash
git clone https://github.com/poorna230/smartattendance.git
cd smartattendance
Install the Environment

Bash
pip install -r requirements.txt
Process Your Images
Ensure your photos are in the dataset/ folder, then run:

Bash
python encode_faces.py
Launch the Streamlit App

Bash
streamlit run app.py
🛠️ Built With
Python 3.11+

Streamlit - Framework for the web interface.

Dlib/Face-Recognition - For deep learning-based facial identification.

OpenCV - For image manipulation and video capture.
