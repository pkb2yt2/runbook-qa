"use strict";

const $ = id => document.getElementById(id);
const state = {key: "", overview: null, selected: null, offset: 0, customerRequest: 0, policyRequest: 0, evaluationRequest: 0, directoryRequest: 0, initialization: 0};
const number = (value, digits = 0) => value == null ? "Unavailable" : Number(value).toLocaleString("en-IN", {maximumFractionDigits: digits});
const percent = value => value == null ? "—" : (value * 100).toFixed(1) + "%";
const title = value => value.replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
const element = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
};

function message(text = "") {
  $("message").textContent = text;
  $("message").hidden = !text;
}

async function request(path, body) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: {"Content-Type": "application/json", ...(state.key ? {"X-API-Key": state.key} : {})},
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: controller.signal,
      cache: "no-store"
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(" ") : data.detail;
      throw new Error(detail || "The request could not be completed.");
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The request took too long. Please try again.");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

function tableRows(target, rows) {
  const fragment = document.createDocumentFragment();
  for (const values of rows) {
    const row = element("tr");
    values.forEach((value, i) => row.append(element("td", value, i > 0 ? "number" : "")));
    fragment.append(row);
  }
  $(target).replaceChildren(fragment);
}

async function loadDirectory() {
  const requestNumber = ++state.directoryRequest;
  const result = await request("/api/customers?limit=50&offset=" + state.offset);
  if (requestNumber !== state.directoryRequest) return;
  $("customerCount").textContent = number(result.total);
  $("previousPage").disabled = state.offset === 0;
  $("nextPage").disabled = state.offset + result.customers.length >= result.total;
  const fragment = document.createDocumentFragment();
  result.customers.forEach(customer => {
    const button = element("button");
    button.type = "button";
    button.dataset.customerId = customer.customer_id;
    button.append(element("span", customer.customer_id), element("span", customer.snapshot_date, "small"));
    button.addEventListener("click", () => loadCustomer(customer.customer_id));
    fragment.append(button);
  });
  $("customerList").replaceChildren(fragment);
  markSelected();
}

function markSelected() {
  $("customerList").querySelectorAll("button").forEach(button => {
    const active = button.dataset.customerId === state.selected;
    button.classList.toggle("selected", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

async function loadCustomer(id) {
  const requestNumber = ++state.customerRequest;
  ++state.policyRequest;
  $("loadCustomer").disabled = true;
  $("customerDetails").hidden = true;
  $("emptyCustomer").hidden = false;
  $("emptyCustomer").textContent = "Loading the customer record…";
  $("policyResult").hidden = true;
  message();
  try {
    const result = await request("/api/customers/" + encodeURIComponent(id.trim()));
    if (requestNumber !== state.customerRequest) return;
    const {customer, risk, dataset} = result;
    state.selected = customer.customer_id;
    $("customerId").value = state.selected;
    $("selectedCustomer").textContent = state.selected;
    $("customerMeta").textContent = title(customer.product) + " · Snapshot " + customer.snapshot_date + " · Limit " + number(customer.credit_limit);
    $("riskProbability").textContent = percent(risk.probability);
    $("riskMeter").value = risk.probability;
    $("currency").textContent = dataset.currency || "";
    tableRows("historyRows", customer.history.map(row => [
      row.month.slice(0, 7), number(row.bill_amount), number(row.payment_amount),
      row.delay_months > 0 ? row.delay_months + " mo" : "No delay"
    ]));
    tableRows("sensitivityRows", risk.sensitivities.map(item => [
      title(item.feature), (item.change_percentage_points > 0 ? "+" : "") + item.change_percentage_points.toFixed(2) + " pp"
    ]));
    tableRows("featureRows", Object.entries(risk.features).map(([name, value]) => [
      title(name), number(value, 4), state.overview.feature_definitions[name] || ""
    ]));
    $("lineage").textContent = "Model run " + risk.run_id + " · Features " + risk.feature_version + " · Dataset " + dataset.fingerprint.slice(0, 12);
    $("policyContext").textContent = "Looking up " + title(customer.product).toLowerCase() + " policies active on " + customer.snapshot_date + ". All policies in this demo are fictional.";
    $("emptyCustomer").hidden = true;
    $("customerDetails").hidden = false;
    markSelected();
  } catch (error) {
    if (requestNumber === state.customerRequest) {
      message(error.message);
      $("emptyCustomer").textContent = "Choose a customer to start the review.";
      state.selected = null;
    }
  } finally {
    if (requestNumber === state.customerRequest) $("loadCustomer").disabled = false;
  }
}

async function findPolicy(event) {
  event.preventDefault();
  if (!state.selected) return;
  const requestNumber = ++state.policyRequest;
  $("findPolicy").disabled = true;
  $("policyResult").hidden = true;
  message();
  try {
    const result = await request("/api/policy/ask", {question: $("policyQuestion").value, customer_id: state.selected});
    if (requestNumber !== state.policyRequest) return;
    $("policyStatus").textContent = result.refused ? result.answer : "Source excerpts · " + result.latency_ms.toFixed(0) + " ms";
    const fragment = document.createDocumentFragment();
    for (const citation of result.citations) {
      const card = element("article", null, "citation");
      card.append(element("h3", citation.section), element("p", citation.quote));
      const source = citation.doc + (citation.version ? " · Version " + citation.version : "")
        + (citation.effective_from ? " · Effective " + citation.effective_from : "");
      card.append(element("p", source, "small subtle"));
      fragment.append(card);
    }
    $("policyCitations").replaceChildren(fragment);
    $("policyResult").hidden = false;
  } catch (error) {
    if (requestNumber === state.policyRequest) message(error.message);
  } finally {
    $("findPolicy").disabled = false;
  }
}

function clearEvaluation() {
  for (const id of ["evaluationSource", "modelMetrics", "modelComparison", "splitSummary", "calibrationRows", "retrievalMisses", "retrievalRows", "retrievalNote", "driftSummary"]) $(id).replaceChildren();
}

async function showEvaluation() {
  const requestNumber = ++state.evaluationRequest;
  clearEvaluation();
  message();
  $("customerView").hidden = true;
  $("evaluationView").hidden = false;
  $("customersTab").classList.remove("active");
  $("evaluationTab").classList.add("active");
  $("customersTab").setAttribute("aria-pressed", "false");
  $("evaluationTab").setAttribute("aria-pressed", "true");
  try {
    const [model, retrieval, drift] = await Promise.all([request("/api/model"), request("/api/evaluation"), request("/api/drift")]);
    if (requestNumber !== state.evaluationRequest) return;
    $("evaluationSource").textContent = model.dataset.source + " · " + model.validation_design;
    const metrics = [["ROC-AUC", model.test.roc_auc], ["Average precision", model.test.average_precision], ["Log loss", model.test.log_loss], ["Brier score", model.test.brier_score]];
    $("modelMetrics").replaceChildren(...metrics.map(([label, value]) => {
      const card = element("div", null, "metric");
      card.append(element("span", label), element("strong", value == null ? "—" : value.toFixed(3)));
      return card;
    }));
    tableRows("modelComparison", Object.entries(model.candidates).map(([name, result]) => [
      title(name), result.validation.log_loss.toFixed(4), name === model.selected_model ? "Yes" : "—"
    ]));
    $("splitSummary").textContent = Object.entries(model.split_counts).map(([split, count]) => title(split) + ": " + number(count)).join(" · ");
    tableRows("calibrationRows", model.test.calibration.map(bin => [percent(bin.predicted), percent(bin.observed), number(bin.count)]));
    $("retrievalMisses").replaceChildren();
    if (retrieval.available) {
      const report = retrieval.report;
      $("retrievalNote").textContent = report.questions + " labeled questions. " + report.note + " Embedding: " + report.embedding.split(":")[0] + ".";
      tableRows("retrievalRows", Object.entries(report.modes).map(([mode, result]) => [
        title(mode), percent(result.recall_at_3), result.mrr == null ? "—" : result.mrr.toFixed(3),
        percent(result.unanswerable_refusal_rate), result.mean_latency_ms.toFixed(1) + " ms"
      ]));
      const preferred = report.modes.hybrid || report.modes.bm25;
      const misses = (preferred.cases || []).filter(item => item.expected_doc ? item.rank == null : !item.refused);
      const emptyText = retrieval.details_available ? "No misses in this regression set." : "Detailed evaluation cases require an admin key.";
      $("retrievalMisses").replaceChildren(...(misses.length ? misses.map(item => element("p", item.question)) : [element("p", emptyText)]));
    } else {
      $("retrievalNote").textContent = retrieval.message;
      $("retrievalRows").replaceChildren();
    }
    const flagged = Object.entries(drift.features).filter(([, value]) => value.flagged).map(([name]) => title(name));
    $("driftSummary").textContent = number(drift.rows) + " customers checked. " + (flagged.length ? "Review these shifts: " + flagged.join(", ") + "." : "No large shifts were flagged by the configured checks.");
  } catch (error) {
    if (requestNumber === state.evaluationRequest) {
      clearEvaluation();
      message(error.message);
    }
  }
}

function showCustomers() {
  ++state.evaluationRequest;
  $("customerView").hidden = false;
  $("evaluationView").hidden = true;
  $("customersTab").classList.add("active");
  $("evaluationTab").classList.remove("active");
  $("customersTab").setAttribute("aria-pressed", "true");
  $("evaluationTab").setAttribute("aria-pressed", "false");
  message();
}

async function initialize() {
  const initialization = ++state.initialization;
  try {
    const overview = await request("/api/overview");
    if (initialization !== state.initialization) return;
    state.overview = overview;
    const dataset = state.overview.dataset;
    $("dataBadge").textContent = dataset.synthetic ? "Synthetic demo" : "Public research data";
    $("datasetNote").textContent = dataset.source + ". " + (dataset.limitations || "");
    await loadDirectory();
  } catch (error) {
    if (initialization !== state.initialization) return;
    $("dataBadge").textContent = "Connection needed";
    message(error.message);
  }
}

$("customerForm").addEventListener("submit", event => {event.preventDefault(); loadCustomer($("customerId").value);});
$("policyForm").addEventListener("submit", findPolicy);
$("evaluationTab").addEventListener("click", showEvaluation);
$("customersTab").addEventListener("click", showCustomers);
$("keyForm").addEventListener("submit", event => {
  event.preventDefault();
  state.key = $("apiKey").value;
  $("apiKey").value = "";
  ++state.customerRequest;
  ++state.policyRequest;
  ++state.directoryRequest;
  state.offset = 0;
  state.selected = null;
  state.overview = null;
  $("loadCustomer").disabled = false;
  $("findPolicy").disabled = false;
  $("customerList").replaceChildren();
  $("customerCount").textContent = "";
  $("emptyCustomer").hidden = false;
  $("emptyCustomer").textContent = "Choose a customer to start the review.";
  clearEvaluation();
  showCustomers();
  $("customerDetails").hidden = true;
  $("policyResult").hidden = true;
  message();
  initialize();
});
$("nextPage").addEventListener("click", async () => {
  state.offset += 50;
  try {await loadDirectory();} catch (error) {state.offset -= 50; message(error.message);}
});
$("previousPage").addEventListener("click", async () => {
  state.offset = Math.max(0, state.offset - 50);
  try {await loadDirectory();} catch (error) {message(error.message);}
});
initialize();
