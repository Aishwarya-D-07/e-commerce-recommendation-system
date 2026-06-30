// Global state for keeping track of evaluation history
let predictionHistory = [];

// Loader controllers
function showLoader(text = "Running predictions...") {
    const wrapper = document.getElementById('loader-wrapper');
    if (wrapper) {
        const textEl = wrapper.querySelector('.loader-text');
        if (textEl) textEl.textContent = text;
        wrapper.classList.add('show');
    }
}

function hideLoader() {
    const wrapper = document.getElementById('loader-wrapper');
    if (wrapper) {
        wrapper.classList.remove('show');
    }
}

// ==========================================
// Prediction Form Handler (analysis.html)
// ==========================================
function runPrediction(event) {
    event.preventDefault();
    showLoader("Evaluating Customer Models...");

    const payload = {
        age: parseInt(document.getElementById('ageInput').value),
        gender: document.getElementById('genderInput').value,
        annual_income: parseFloat(document.getElementById('incomeInput').value),
        product_category: document.getElementById('categoryInput').value,
        total_orders: parseInt(document.getElementById('ordersInput').value),
        average_rating: parseFloat(document.getElementById('ratingInput').value),
        last_purchase_days: parseInt(document.getElementById('lastPurchaseInput').value)
    };

    fetch('/api/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
    })
    .then(response => response.json())
    .then(data => {
        hideLoader();
        
        const alertEl = document.getElementById('predictionAlert');
        if (data.error) {
            alertEl.className = "alert alert-danger mb-3";
            alertEl.textContent = data.error;
            return;
        }

        // Show results dashboard and hide welcome card
        document.getElementById('welcomePlaceholderCard').style.display = 'none';
        document.getElementById('predictionResultsDashboard').style.display = 'block';
        document.getElementById('exportCsvBtn').style.display = 'inline-block';
        document.getElementById('exportPdfBtn').style.display = 'inline-block';

        // Render metrics
        document.getElementById('predSpendingVal').textContent = `$${data.predicted_spending.toFixed(2)}`;
        
        // Purchase Likelihood
        document.getElementById('predPurchaseProbVal').textContent = `${data.purchase_probability.toFixed(1)}%`;
        document.getElementById('predPurchaseProbProgress').style.width = `${data.purchase_probability}%`;
        
        // Churn Risk
        document.getElementById('predChurnProbVal').textContent = `${data.churn_risk.toFixed(1)}%`;
        const churnBar = document.getElementById('predChurnProbProgress');
        churnBar.style.width = `${data.churn_risk}%`;
        
        // Color code Churn Risk
        if (data.churn_risk < 30) {
            churnBar.className = "progress-bar bg-success";
        } else if (data.churn_risk < 70) {
            churnBar.className = "progress-bar bg-warning";
        } else {
            churnBar.className = "progress-bar bg-danger";
        }

        // Customer Segment
        const segmentBadge = document.getElementById('predSegmentVal');
        segmentBadge.textContent = data.customer_segment;
        
        // Color code segment
        segmentBadge.className = "badge rounded-pill px-4 py-2 mt-1 fs-5 fw-bold ";
        let segmentDesc = "";
        if (data.customer_segment === "Premium") {
            segmentBadge.classList.add("bg-warning", "text-dark");
            segmentDesc = "High-income power shoppers with high ticket orders.";
        } else if (data.customer_segment === "Budget") {
            segmentBadge.classList.add("bg-info", "text-dark");
            segmentDesc = "Value-seeking customer buying frequently with smaller order sizes.";
        } else if (data.customer_segment === "Inactive") {
            segmentBadge.classList.add("bg-secondary");
            segmentDesc = "Dormant accounts showing high inactivity intervals.";
        } else {
            segmentBadge.classList.add("bg-primary");
            segmentDesc = "Average spending and purchasing frequencies.";
        }
        document.getElementById('predSegmentDesc').textContent = segmentDesc;

        // Render Recommendations
        const recList = document.getElementById('recommendationsList');
        recList.innerHTML = '';
        data.recommendations.forEach((item, index) => {
            recList.innerHTML += `
                <div class="rec-card d-flex justify-content-between align-items-center mb-2">
                    <div>
                        <div class="text-white fw-bold text-sm">${index + 1}. ${item.Product_Name}</div>
                        <span class="text-xs text-muted">Category: ${item.Product_Category} | Avg Price: $${item.Avg_Price.toFixed(2)}</span>
                    </div>
                    <div class="text-end">
                        <span class="badge bg-indigo-subtle text-indigo px-2.5 py-1 text-xs">Match Score: ${item.Score}%</span>
                        <div class="text-xs text-warning mt-1"><i class="fa-solid fa-star me-1"></i>${item.Rating}</div>
                    </div>
                </div>
            `;
        });

        // Add to prediction history stack
        predictionHistory.push({
            Age: payload.age,
            Gender: payload.gender,
            Annual_Income: payload.annual_income,
            Product_Category: payload.product_category,
            Total_Orders: payload.total_orders,
            Average_Rating: payload.average_rating,
            Last_Purchase_Days: payload.last_purchase_days,
            Predicted_Spending: data.predicted_spending,
            Purchase_Probability: data.purchase_probability,
            Customer_Segment: data.customer_segment,
            Churn_Risk: data.churn_risk
        });

        // Set alert success banner
        alertEl.className = "alert alert-success d-block mb-3";
        alertEl.innerHTML = `<i class="fa-solid fa-circle-check me-2"></i>ML Pipeline prediction executed successfully! Model matrices loaded.`;
    })
    .catch(err => {
        hideLoader();
        console.error(err);
        const alertEl = document.getElementById('predictionAlert');
        alertEl.className = "alert alert-danger d-block mb-3";
        alertEl.textContent = "Unable to connect to Flask prediction endpoint. Verify model files are loaded.";
    });
}

function clearProfilerForm() {
    document.getElementById('profilerForm').reset();
    document.getElementById('welcomePlaceholderCard').style.display = 'flex';
    document.getElementById('predictionResultsDashboard').style.display = 'none';
    document.getElementById('exportCsvBtn').style.display = 'none';
    document.getElementById('exportPdfBtn').style.display = 'none';
    const alertEl = document.getElementById('predictionAlert');
    alertEl.className = "alert d-none";
}

// ==========================================
// CSV & PDF Exporters
// ==========================================
function exportPredictionsToCSV() {
    if (predictionHistory.length === 0) return;
    
    showLoader("Preparing CSV export...");
    
    fetch('/api/export_predictions_csv', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ predictions: predictionHistory })
    })
    .then(response => response.blob())
    .then(blob => {
        hideLoader();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = "customer_predictions.csv";
        document.body.appendChild(a);
        a.click();
        a.remove();
    })
    .catch(err => {
        hideLoader();
        alert("Failed to export predictions. Check console logs.");
        console.error(err);
    });
}

function exportReportToPDF() {
    window.print();
}

// ==========================================
// Recommender Functions (recommendation.html)
// ==========================================
function searchCustomersForRec() {
    const query = document.getElementById('custSearchInput').value;
    const cat = document.getElementById('custCategoryFilter').value;
    
    showLoader("Searching Database...");
    
    fetch(`/api/search_customers?query=${encodeURIComponent(query)}&category=${cat}`)
    .then(res => res.json())
    .then(data => {
        hideLoader();
        const wrapper = document.getElementById('searchResultsListWrapper');
        const tbody = document.getElementById('searchResultsTableBody');
        tbody.innerHTML = '';
        
        if (data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" class="text-center text-muted">No records match the filters.</td></tr>';
            wrapper.style.display = 'block';
            return;
        }
        
        data.slice(0, 10).forEach(row => { // Limit display to 10 rows
            tbody.innerHTML += `
                <tr>
                    <td><span class="text-indigo font-monospace">${row.Customer_ID}</span></td>
                    <td class="fw-bold text-white">${row.Customer_Name}</td>
                    <td>${row.Age}</td>
                    <td>${row.Gender}</td>
                    <td>$${row.Annual_Income.toLocaleString()}</td>
                    <td><span class="badge bg-secondary">${row.Product_Category}</span></td>
                    <td>
                        <button onclick="loadCustomerRecommendations('${row.Customer_ID}')" class="btn btn-sm btn-indigo"><i class="fa-solid fa-wand-magic-sparkles me-1"></i>Select</button>
                    </td>
                </tr>
            `;
        });
        
        wrapper.style.display = 'block';
    })
    .catch(err => {
        hideLoader();
        console.error(err);
        alert("Customer search query failed.");
    });
}

function loadCustomerRecommendations(customerId) {
    showLoader("Calculating Neighbor Similarities...");
    
    fetch(`/api/customer_recommendations?customer_id=${customerId}`)
    .then(res => res.json())
    .then(data => {
        hideLoader();
        
        if (data.error) {
            alert(data.error);
            return;
        }

        // Show results dashboard
        document.getElementById('recResultsWrapper').style.display = 'block';
        document.getElementById('searchResultsListWrapper').style.display = 'none';
        
        // Populate target customer details
        const target = data.target_customer;
        document.getElementById('targetNameVal').textContent = target.Customer_Name;
        document.getElementById('targetIdVal').textContent = target.Customer_ID;
        document.getElementById('targetDemographicsVal').textContent = `${target.Age} / ${target.Gender}`;
        document.getElementById('targetIncomeVal').textContent = `$${target.Annual_Income.toLocaleString()}`;
        document.getElementById('targetSpendingScoreVal').textContent = target.Spending_Score;
        document.getElementById('targetCategoryVal').textContent = target.Product_Category;
        document.getElementById('targetDaysVal').textContent = `${target.Last_Purchase_Days} days`;
        
        // segment badge
        const segmentBadge = document.getElementById('targetSegmentBadge');
        segmentBadge.textContent = target.Customer_Segment || "Regular";
        
        segmentBadge.className = "badge px-3 py-1.5 fs-7 fw-bold uppercase ";
        if (target.Customer_Segment === "Premium") {
            segmentBadge.classList.add("bg-warning", "text-dark");
        } else if (target.Customer_Segment === "Budget") {
            segmentBadge.classList.add("bg-info", "text-dark");
        } else if (target.Customer_Segment === "Inactive") {
            segmentBadge.classList.add("bg-secondary");
        } else {
            segmentBadge.classList.add("bg-primary");
        }

        // Populate Recommended Products
        const recList = document.getElementById('targetRecsList');
        recList.innerHTML = '';
        if (data.recommendations.length === 0) {
            recList.innerHTML = '<div class="text-center text-muted py-3">No recommendations calculated.</div>';
        } else {
            data.recommendations.forEach((item, index) => {
                recList.innerHTML += `
                    <div class="rec-card d-flex justify-content-between align-items-center mb-2">
                        <div>
                            <div class="text-white fw-bold text-sm">${index + 1}. ${item.Product_Name}</div>
                            <span class="text-xs text-muted">Category: ${item.Product_Category} | Avg Price: $${item.Avg_Price.toFixed(2)}</span>
                        </div>
                        <div class="text-end">
                            <span class="badge bg-indigo-subtle text-indigo px-2.5 py-1 text-xs">Match: ${item.Score}%</span>
                            <div class="text-xs text-warning mt-1"><i class="fa-solid fa-star me-1"></i>${item.Rating}</div>
                        </div>
                    </div>
                `;
            });
        }

        // Populate Similar Customers Table
        const similarTbody = document.getElementById('similarCustomersTableBody');
        similarTbody.innerHTML = '';
        data.similar_customers.forEach(row => {
            similarTbody.innerHTML += `
                <tr>
                    <td>
                        <span class="text-white fw-semibold block">${row.Customer_Name}</span>
                        <span class="text-xs text-muted font-monospace">${row.Customer_ID}</span>
                    </td>
                    <td>
                        <div class="d-flex align-items-center">
                            <div class="progress bg-dark flex-grow-1 me-2 border border-secondary border-opacity-10" style="height: 6px; width: 60px;">
                                <div class="progress-bar bg-success" style="width: ${row.Similarity_Score}%"></div>
                            </div>
                            <span class="text-xs text-success fw-bold">${row.Similarity_Score}%</span>
                        </div>
                    </td>
                    <td>${row.Age} / ${row.Gender[0]}</td>
                    <td>$${row.Annual_Income.toLocaleString()}</td>
                    <td>
                        <span class="text-warning">${row.Spending_Score}</span>
                    </td>
                    <td><span class="badge bg-secondary">${row.Product_Category}</span></td>
                    <td><span class="text-muted text-xs">${row.Purchase_Amount.toFixed(2)} USD</span></td>
                </tr>
            `;
        });
    })
    .catch(err => {
        hideLoader();
        console.error(err);
        alert("Recommendations query failed.");
    });
}

// ==========================================
// Theme Toggler Switch (Light/Dark)
// ==========================================
function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute('data-theme') || 'light';
    const newTheme = currentTheme === 'light' ? 'dark' : 'light';
    
    document.documentElement.setAttribute('data-theme', newTheme);
    localStorage.setItem('theme', newTheme);
    
    updateThemeToggleIcon(newTheme);
}

function updateThemeToggleIcon(theme) {
    const btnIcon = document.querySelector('#themeToggleBtn i');
    if (btnIcon) {
        if (theme === 'dark') {
            btnIcon.className = 'fa-solid fa-sun';
        } else {
            btnIcon.className = 'fa-solid fa-moon';
        }
    }
}

// Sync the theme icon status on load
document.addEventListener('DOMContentLoaded', () => {
    const currentTheme = document.documentElement.getAttribute('data-theme') || 'light';
    updateThemeToggleIcon(currentTheme);
});

