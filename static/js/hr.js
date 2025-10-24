document.getElementById("jdForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = document.getElementById("jd_file").files[0];
  if (!file) return alert("Vui lòng chọn file JD!");

  const resultDiv = document.getElementById("result");
  resultDiv.innerHTML = `<p class="text-center text-muted mt-4">Đang xử lý JD...</p>`;

  const formData = new FormData();
  formData.append("jd_file", file);

  const res = await fetch("/upload_job", { method: "POST", body: formData });
  const data = await res.json();

  if (data.error)
    return (resultDiv.innerHTML = `<p class="text-danger">${data.error}</p>`);

  const cvs = data.top_candidates || [];

  let html = `<div class="cv-card p-3">
    <h5> JD: ${file.name}</h5>
    <hr><h5> Top Ứng viên phù hợp:</h5>`;

  cvs.forEach((c) => {
    html += `<div class="job-card">
       <strong>${c.name}</strong> — ${c.email}<br>
       ${Math.round(c.similarity)}% |  ${Math.round(
      c.skill_match_percent
    )}% |  ${Math.round(c.final_score_percent)}%
    </div>`;
  });

  html += `<canvas id="cvChart" height="320"></canvas></div>`;
  resultDiv.innerHTML = html;

  if (cvs.length) renderJobChart("cvChart", cvs);
});
