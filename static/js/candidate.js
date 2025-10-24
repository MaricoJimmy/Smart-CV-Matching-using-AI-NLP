Chart.register(ChartDataLabels);
const form = document.getElementById("cvForm");
const resultDiv = document.getElementById("result");
let chartInstance = null;

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("cv_file").files[0];
  if (!file) return alert("Vui lòng chọn CV!");

  resultDiv.innerHTML = `
    <div class="spinner-container">
      <div class="spinner-border text-success" style="width:3rem;height:3rem;"></div>
      <p class="loading-text mt-3">Đang xử lý CV, vui lòng chờ trong giây lát...</p>
    </div>`;

  const formData = new FormData();
  formData.append("cv_file", file);

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    if (!res.ok) throw new Error("Lỗi server");
    const data = await res.json();

    if (data.error) {
      resultDiv.innerHTML = `<p class="text-danger text-center">${data.error}</p>`;
      return;
    }

    const jobs = data.top_matches || [];
    const ner = data.ner || {};
    let html = `
      <div class="cv-card">
        <h5> CV: ${file.name}</h5>
        <p><strong> Tên:</strong> ${ner.name || "Không rõ"}</p>
        <p><strong> Email:</strong> ${ner.email || "Không rõ"}</p>
        <p><strong> SĐT:</strong> ${ner.phone || "Không rõ"}</p>
        <p><strong> Kỹ năng:</strong> ${
          (ner.skills || []).join(", ") || "Không rõ"
        }</p>
        <hr>
        <h5> Top 5 Công việc phù hợp:</h5>`;

    if (!jobs.length)
      html += `<p class="text-center text-muted">Không tìm thấy công việc phù hợp.</p>`;
    else {
      jobs.forEach((j) => {
        const finalScore = Math.min(
          Math.round(j.final_score_percent || 0),
          100
        );
        const sim = Math.round((j.similarity || 0) * 100);
        const skill = Math.round(j.skill_match_percent || 0);
        html += `
          <div class="job-card" onclick="showJobDetail(${j.job_idx})">
            <strong> ${j.job_file || "Không rõ tiêu đề"}</strong><br>
            <strong> Công ty:</strong> ${j.company || "Không rõ"}<br>
            <strong> Similarity:</strong> ${sim}% |
            <strong> Skill Match:</strong> ${skill}% |
            <strong> Final:</strong> ${finalScore}%<br>
            <small><em>Kỹ năng trùng khớp:</em> ${
              j.matched_skills?.join(", ") || "Không có"
            }</small>
          </div>`;
      });
      html += `<canvas id="jobChart" height="320"></canvas>`;
    }

    html += `</div>`;
    resultDiv.innerHTML = html;

    // Vẽ biểu đồ
    if (jobs.length) {
      const ctx = document.getElementById("jobChart").getContext("2d");
      const labels = jobs.map((j) => j.job_file);
      const simData = jobs.map((j) =>
        Math.min(Math.round((j.similarity || 0) * 100), 100)
      );
      const skillData = jobs.map((j) =>
        Math.min(Math.round(j.skill_match_percent || 0), 100)
      );
      const finalData = jobs.map((j) =>
        Math.min(Math.round(j.final_score_percent || 0), 100)
      );

      if (chartInstance) chartInstance.destroy();
      chartInstance = new Chart(ctx, {
        data: {
          labels,
          datasets: [
            {
              type: "bar",
              label: "Similarity (%)",
              data: simData,
              backgroundColor: "rgba(54,162,235,0.7)",
              borderRadius: 5,
            },
            {
              type: "bar",
              label: "Skill Match (%)",
              data: skillData,
              backgroundColor: "rgba(255,206,86,0.7)",
              borderRadius: 5,
            },
            {
              type: "line",
              label: "Final Score (%)",
              data: finalData,
              borderColor: "rgba(75,192,192,1)",
              borderWidth: 3,
              tension: 0.3,
              pointBackgroundColor: "rgba(75,192,192,1)",
              pointRadius: 5,
            },
          ],
        },
        options: {
          responsive: true,
          plugins: {
            legend: { position: "top" },
            datalabels: {
              color: "#000",
              anchor: "end",
              align: "top",
              font: { weight: "bold" },
              formatter: (val) => val + "%",
            },
          },
          scales: {
            y: {
              beginAtZero: true,
              max: 100,
              title: { display: true, text: "Tỷ lệ (%)" },
            },
            x: { ticks: { autoSkip: false, maxRotation: 25 } },
          },
        },
        plugins: [ChartDataLabels],
      });
    }
  } catch (err) {
    resultDiv.innerHTML = `<p class="text-danger text-center"> Lỗi: ${err.message}</p>`;
  }
});

// Modal xem chi tiết job
async function showJobDetail(jobIdx) {
  const modalBody = document.getElementById("jobModalBody");
  const modal = new bootstrap.Modal(document.getElementById("jobModal"));
  modalBody.innerHTML = `<p class="text-secondary text-center"> Đang tải chi tiết...</p>`;
  modal.show();

  try {
    const res = await fetch(`/job_detail/${jobIdx}`);
    if (!res.ok) throw new Error("Không thể tải chi tiết công việc");
    const job = await res.json();

    modalBody.innerHTML = `
      <h4>${job.job_title || "Không rõ tiêu đề"}</h4>
      <p><strong> Công ty:</strong> ${job.company || "Không rõ"}</p>
      <p><strong> Lương:</strong> ${job.salary || "Không rõ"}</p>
      <p><strong> Địa điểm:</strong> ${job.location || "Không rõ"}</p>
      <p><strong> Kinh nghiệm:</strong> ${job.experience || "Không rõ"}</p>
      <p><strong> Hạn nộp:</strong> ${job.deadline || "Không rõ"}</p>
      <hr>
      <h6> Mô tả công việc</h6>
      <p style="white-space: pre-line;">${
        job.description || "Không có mô tả."
      }</p>`;
  } catch (err) {
    modalBody.innerHTML = `<p class="text-danger text-center"> ${err.message}</p>`;
  }
}
