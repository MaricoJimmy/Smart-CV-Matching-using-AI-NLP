Chart.register(ChartDataLabels);

function renderJobChart(canvasId, jobs) {
  const ctx = document.getElementById(canvasId).getContext("2d");
  const labels = jobs.map((j) => j.job_file || j.cv_file);
  const sim = jobs.map((j) => Math.round(j.similarity || 0));
  const skill = jobs.map((j) => Math.round(j.skill_match_percent || 0));
  const final = jobs.map((j) => Math.round(j.final_score_percent || 0));

  if (window.chartInstance) window.chartInstance.destroy();

  window.chartInstance = new Chart(ctx, {
    data: {
      labels,
      datasets: [
        {
          type: "bar",
          label: "Similarity (%)",
          data: sim,
          backgroundColor: "rgba(54,162,235,0.7)",
        },
        {
          type: "bar",
          label: "Skill Match (%)",
          data: skill,
          backgroundColor: "rgba(255,206,86,0.7)",
        },
        {
          type: "line",
          label: "Final Score (%)",
          data: final,
          borderColor: "rgba(75,192,192,1)",
          borderWidth: 3,
          tension: 0.3,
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
      },
    },
    plugins: [ChartDataLabels],
  });
}
