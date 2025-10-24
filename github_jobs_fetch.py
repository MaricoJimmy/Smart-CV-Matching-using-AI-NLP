# github_jobs_selenium.py
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time

# 1. Cấu hình Chrome Headless
chrome_options = Options()
chrome_options.add_argument("--headless")  # chạy chế độ ẩn
chrome_options.add_argument("--no-sandbox")
chrome_options.add_argument("--disable-dev-shm-usage")

#2. Khởi tạo driver tự động tải ChromeDriver phù hợp
service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service, options=chrome_options)

#3. URL cần fetch
URL = "https://remoteok.com/remote-dev-jobs"  # ví dụ site jobs public
driver.get(URL)
time.sleep(5)  # chờ load trang

# 4. Lấy dữ liệu job
jobs = []
job_elements = driver.find_elements("css selector", "tr.job")  # selector tùy site

for job in job_elements:
    title = job.get_attribute("data-position")
    company = job.get_attribute("data-company")
    location = job.get_attribute("data-location")
    date_posted = job.get_attribute("data-date")
    jobs.append({
        "job_title": title,
        "company": company,
        "location": location,
        "date_posted": date_posted
    })

driver.quit()

# 5. Lưu CSV 
if jobs:
    df = pd.DataFrame(jobs)
    df.to_csv("remote_jobs.csv", index=False)
    print(f"Đã lưu {len(jobs)} jobs vào remote_jobs.csv")
else:
    print("Không lấy được job nào.")
