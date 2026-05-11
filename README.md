# 📸 Smart Attendance System

An AI-powered attendance system that uses **Face Recognition** to automatically mark attendance in real time through a simple **Streamlit** web app.

---

## 🚀 Features

* Real-time face recognition
* Automatic attendance marking
* Webcam support
* CSV attendance storage
* Easy user registration
* Simple and clean UI

---

## 🛠️ Technologies Used

* Python
* Streamlit
* OpenCV
* Face Recognition
* Pandas

---

## 📂 Project Structure

```bash
Smart-Attendance-System/
│
├── app.py
├── encode_faces.py
├── requirements.txt
├── attendance.csv
├── dataset/
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/smart-attendance-system.git
cd smart-attendance-system
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📸 Add Dataset

Add images of users inside the `dataset/` folder.

Example:

```bash
dataset/
├── Poorna/
│   ├── img1.jpg
│   └── img2.jpg
```

---

## 🧠 Train the Model

```bash
python encode_faces.py
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 📝 Attendance Output

Attendance is automatically saved in:

```bash
attendance.csv
```

---

## 🌟 Future Improvements

* Database integration
* Admin dashboard
* Cloud deployment
* Mobile support

---

## 👨‍💻 Author

**Poorna Chandra Rao**
