
async function analyzeComment() {

    const comment = document.getElementById("comment").value.trim();

    const button = document.getElementById("analyzeBtn");
    const loading = document.getElementById("loading");
    const results = document.getElementById("results");

    if (!comment) {
        alert("Please enter a comment.");
        return;
    }

    button.disabled = true;
    loading.textContent = "Analyzing comment using CALAN-v2...";
    results.classList.add("hidden");

    try {

        const response = await fetch(
            "http://127.0.0.1:8000/predict",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    comment: comment
                })
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed.");
        }

        document.getElementById("status").textContent =
            "Result: " + data.status;

        const detectedDiv = document.getElementById("detectedLabels");

        detectedDiv.innerHTML = "";

        if (data.detected_labels.length === 0) {
            detectedDiv.textContent = "No toxicity categories detected.";
        } else {
            data.detected_labels.forEach(label => {

                const span = document.createElement("span");
                span.className = "label";
                span.textContent = label.replaceAll("_", " ");

                detectedDiv.appendChild(span);
            });
        }

        const predictionsDiv = document.getElementById("predictions");

        predictionsDiv.innerHTML = "";

        data.predictions.forEach(item => {

            const percentage = item.percentage;

            const div = document.createElement("div");
            div.className = "prediction";

            const header = document.createElement("div");
            header.className = "prediction-header";

            const label = document.createElement("span");
            label.textContent = item.label.replaceAll("_", " ");

            const score = document.createElement("span");
            score.textContent = percentage + "%";

            header.appendChild(label);
            header.appendChild(score);

            const progress = document.createElement("div");
            progress.className = "progress";

            const bar = document.createElement("div");
            bar.className = "progress-bar";
            bar.style.width = percentage + "%";

            progress.appendChild(bar);

            div.appendChild(header);
            div.appendChild(progress);

            predictionsDiv.appendChild(div);
        });

        results.classList.remove("hidden");

    } catch (error) {

        alert("Error: " + error.message);

    } finally {

        button.disabled = false;
        loading.textContent = "";

    }
}
