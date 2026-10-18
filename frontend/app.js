const API_URL = "http://127.0.0.1:8000";
const form = document.querySelector("#prediction-form");
const resultCard = document.querySelector("#result-card");
const errorMessage = document.querySelector("#form-error");
const submitButton = form.querySelector("button");
const buttonLabel = document.querySelector("#button-label");

const numericFields = new Set([
  "price",
  "payment_record_count",
  "successful_payment_count",
  "failed_payment_count",
  "total_successful_payments",
  "days_since_last_payment",
]);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMessage.textContent = "";
  submitButton.disabled = true;
  submitButton.classList.add("loading");
  buttonLabel.textContent = "Analyzing...";

  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());
  for (const field of numericFields) payload[field] = Number(payload[field]);

  try {
    const response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail =
        typeof data.detail === "string"
          ? data.detail
          : data.detail?.invalid_values
            ? `${data.detail.message} Invalid values: ${Object.entries(
                data.detail.invalid_values,
              )
                .map(([field, value]) => `${field}="${value}"`)
                .join(", ")}`
            : data.detail?.message ||
            data.detail?.[0]?.msg ||
            "Please check the entered values.";
      throw new Error(detail);
    }
    renderResult(data);
  } catch (error) {
    errorMessage.textContent =
      error.message.includes("Failed to fetch")
        ? "Could not reach the API. Make sure FastAPI is running on port 8000."
        : error.message;
  } finally {
    submitButton.disabled = false;
    submitButton.classList.remove("loading");
    buttonLabel.textContent = "Check churn risk";
  }
});

function renderResult(data) {
  const probability = data.churn_probability * 100;
  const isHighRisk = data.risk_level === "High";
  const riskClass = `risk-${data.risk_level.toLowerCase()}`;
  resultCard.innerHTML = `
    <div class="result-header">
      <div>
        <p>Prediction result</p>
        <h2>${isHighRisk ? "Customer may churn" : "Customer looks healthy"}</h2>
      </div>
      <span class="risk-badge ${riskClass}">
        ${data.risk_level} risk
      </span>
    </div>
    <div class="probability">${probability.toFixed(1)}<span>%</span></div>
    <div class="meter" aria-label="${probability.toFixed(1)}% churn probability">
      <div class="meter-fill" style="width: ${Math.min(probability, 100)}%"></div>
    </div>
    <p class="result-message">
      ${isHighRisk
      ? "Consider reaching out with support or a retention offer."
      : "There are currently no strong signals that this customer will churn."}
    </p>
  `;
}
