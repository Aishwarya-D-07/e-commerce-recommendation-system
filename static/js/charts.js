let monthlyChart = null;
let categoryChart = null;
let productsChart = null;

// Page initialization
document.addEventListener("DOMContentLoaded", () => {
    // Load chart data
    refreshDashboard();
    
    // Wire search listeners
    const searchInp = document.getElementById("quickSearchInput");
    const filterCat = document.getElementById("quickCategoryFilter");
    
    if (searchInp) {
        searchInp.addEventListener("input", runQuickLookup);
    }
    if (filterCat) {
        filterCat.addEventListener("change", runQuickLookup);
    }
    
    // Run initial search
    runQuickLookup();
});

function refreshDashboard() {
    showLoader("Fetching Dashboard Data...");
    
    fetch('/api/dashboard_charts_data')
    .then(res => res.json())
    .then(data => {
        hideLoader();
        
        if (data.error) {
            console.error(data.error);
            return;
        }
        
        renderMonthlySales(data.monthly_sales);
        renderCategoryRevenue(data.category_revenue);
        renderTopProducts(data.top_products);
    })
    .catch(err => {
        hideLoader();
        console.error("Dashboard charts data query failed: ", err);
    });
}

function renderMonthlySales(salesData) {
    const ctx = document.getElementById('monthlyTrendChart');
    if (!ctx) return;

    const labels = salesData.map(row => row.month_val);
    const revenue = salesData.map(row => row.monthly_revenue);
    const orders = salesData.map(row => row.monthly_orders);
    
    if (monthlyChart) monthlyChart.destroy();
    
    monthlyChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Monthly Revenue ($)',
                    data: revenue,
                    borderColor: '#6c5ce7',
                    backgroundColor: 'rgba(108, 92, 231, 0.1)',
                    borderWidth: 3,
                    fill: true,
                    tension: 0.3,
                    yAxisID: 'y'
                },
                {
                    label: 'Monthly Orders',
                    data: orders,
                    borderColor: '#00cec9',
                    backgroundColor: 'transparent',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    fill: false,
                    tension: 0.3,
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#f3f0ff', font: { family: 'Inter', size: 12 } }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9f99be' }
                },
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9f99be', callback: value => '$' + value.toLocaleString() }
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { color: '#9f99be' }
                }
            }
        }
    });
}

function renderCategoryRevenue(catData) {
    const ctx = document.getElementById('categoryRevenueChart');
    if (!ctx) return;

    const labels = catData.map(row => row.Product_Category);
    const revenue = catData.map(row => row.revenue);
    
    if (categoryChart) categoryChart.destroy();
    
    categoryChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: revenue,
                backgroundColor: ['#ff7675', '#74b9ff', '#55efc4', '#ffeaa7', '#a29bfe'],
                borderColor: '#171228',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#f3f0ff', font: { family: 'Inter', size: 11 } }
                }
            }
        }
    });
}

function renderTopProducts(prodData) {
    const ctx = document.getElementById('topProductsChart');
    if (!ctx) return;

    const labels = prodData.map(row => row.Product_Name);
    const units = prodData.map(row => row.units_sold);
    const sales = prodData.map(row => row.total_sales);
    
    if (productsChart) productsChart.destroy();
    
    productsChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Revenue Sales ($)',
                data: sales,
                backgroundColor: 'rgba(253, 203, 110, 0.75)',
                borderColor: '#fdcb6e',
                borderWidth: 1
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9f99be', callback: value => '$' + value.toLocaleString() }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#f3f0ff' }
                }
            }
        }
    });
}

function runQuickLookup() {
    const searchVal = document.getElementById("quickSearchInput").value;
    const catVal = document.getElementById("quickCategoryFilter").value;
    
    fetch(`/api/search_customers?query=${encodeURIComponent(searchVal)}&category=${catVal}`)
    .then(res => res.json())
    .then(data => {
        const tbody = document.getElementById("quickCustomerTableBody");
        if (!tbody) return;
        
        tbody.innerHTML = "";
        if (data.length === 0) {
            tbody.innerHTML = `<tr><td colspan="7" class="text-center text-muted">No records match filters.</td></tr>`;
            return;
        }
        
        // Show up to 15 records in the quick table
        data.slice(0, 15).forEach(row => {
            let badgeClass = "bg-primary";
            if (row.Customer_Segment === "Premium") badgeClass = "bg-warning text-dark";
            else if (row.Customer_Segment === "Budget") badgeClass = "bg-info text-dark";
            else if (row.Customer_Segment === "Inactive") badgeClass = "bg-secondary";
            
            tbody.innerHTML += `
                <tr>
                    <td><span class="font-monospace text-indigo text-xs">${row.Customer_ID}</span></td>
                    <td class="fw-bold text-white">${row.Customer_Name}</td>
                    <td>${row.Age}</td>
                    <td>$${row.Annual_Income.toLocaleString()}</td>
                    <td><span class="badge bg-secondary-subtle text-xs">${row.Product_Category}</span></td>
                    <td class="text-success">$${row.Purchase_Amount.toFixed(2)}</td>
                    <td><span class="badge ${badgeClass} text-xs font-semibold uppercase">${row.Customer_Segment || "Regular"}</span></td>
                </tr>
            `;
        });
    })
    .catch(err => {
        console.error("Quick customer lookup query failed: ", err);
    });
}
