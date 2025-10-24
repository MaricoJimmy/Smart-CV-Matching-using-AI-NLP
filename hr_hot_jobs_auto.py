# hr_hot_jobs_auto.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
from apscheduler.schedulers.background import BackgroundScheduler
import requests
from datetime import datetime

app = Flask(__name__)

CSV_FILE = "remote_jobs.csv"
FETCH_INTERVAL_HOURS = 24  # fetch mỗi 24h

#1. Hàm fetch job từ Remotive API
def fetch_remote_jobs():
    print(f"[{datetime.now()}] Bắt đầu fetch job...")
    BASE_URL = "https://remotive.com/api/remote-jobs"
    try:
        response = requests.get(BASE_URL, timeout=15)
        if response.status_code != 200:
            print(f"Lỗi fetch Remotive API: {response.status_code}")
            return
        data = response.json().get("jobs", [])
        if not data:
            print("Không có jobs hợp lệ")
            return
        jobs_list = []
        for j in data:
            jobs_list.append({
                "job_title": j.get("title"),
                "company": j.get("company_name"),
                "location": j.get("candidate_required_location"),
                "date_posted": j.get("publication_date"),
                "url": j.get("url")
            })
        df = pd.DataFrame(jobs_list)
        df['date_posted'] = pd.to_datetime(df['date_posted'], errors='coerce')
        df.to_csv(CSV_FILE, index=False)
        print(f"Đã lưu {len(df)} jobs vào {CSV_FILE}")
    except Exception as e:
        print("Lỗi fetch:", e)

#2. Scheduler chạy định kỳ
scheduler = BackgroundScheduler()
scheduler.add_job(fetch_remote_jobs, 'interval', hours=FETCH_INTERVAL_HOURS)
scheduler.start()

# Fetch ngay lần đầu
fetch_remote_jobs()

#3. Flask routes
@app.route("/")
@app.route("/hr")
def hr_dashboard():
    """Dashboard HR"""
    return render_template("hr_hot_jobs.html", title="HR Hot Jobs Dashboard")

@app.route("/hot_jobs")
def hot_jobs():
    if not os.path.exists(CSV_FILE):
        return jsonify({"error": "Chưa có dữ liệu jobs", "labels": [], "counts": []}), 500
    try:
        df = pd.read_csv(CSV_FILE)
        df['date_posted'] = pd.to_datetime(df['date_posted'], errors='coerce')
        df = df.dropna(subset=['date_posted'])
    except Exception as e:
        return jsonify({"error": f"Lỗi đọc CSV: {e}", "labels": [], "counts": []}), 500

    # Params
    try:
        months = int(request.args.get("months", 3))
    except:
        months = 3
    company = request.args.get("company", "").strip()
    try:
        top_n = int(request.args.get("top_n", 10))
    except:
        top_n = 10

    cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=30*months)
    recent_jobs = df[df['date_posted'] >= cutoff_date]

    if company:
        recent_jobs = recent_jobs[recent_jobs['company'].str.contains(company, case=False, na=False)]

    hot_jobs = recent_jobs['job_title'].value_counts().head(top_n)

    return jsonify({
        "labels": hot_jobs.index.tolist(),
        "counts": hot_jobs.values.tolist()
    })


#4. Run server
if __name__ == "__main__":
    print("Server chạy tại http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
