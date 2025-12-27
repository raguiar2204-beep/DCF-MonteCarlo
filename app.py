from flask import Flask, render_template, request
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/results', methods=['POST'])
def results():
    try:
        # ================================+
        # RETRIEVE USER INPUTS            |
        # ================================+
        TICKER = request.form['ticker'].upper()
        YEARS = int(request.form['years'])
        SIMULATIONS = int(request.form['simulations'])
        HISTORY_YEARS = int(request.form['history_years'])

        BASE_REVENUE_GROWTH = float(request.form['base_revenue_growth'])
        REVENUE_GROWTH_STD = float(request.form['revenue_growth_std'])

        BASE_TERMINAL_GROWTH = float(request.form['base_terminal_growth'])
        TERMINAL_GROWTH_STD = float(request.form['terminal_growth_std'])

        BASE_WACC_SPREAD = float(request.form['base_wacc_spread'])
        WACC_STD = float(request.form['wacc_std'])

        RISK_FREE_RATE = float(request.form['risk_free_rate'])
        MARKET_RETURN = float(request.form['market_return'])

        # ================================+
        # LOAD DATA                       |
        # ================================+
        stock = yf.Ticker(TICKER)
        financials = stock.financials
        balance_sheet = stock.balance_sheet
        cashflow = stock.cashflow
        info = stock.info

        # Check if financial data is available
        if financials.empty or cashflow.empty or balance_sheet.empty or not info:
            return render_template('error.html', message=f"Could not retrieve comprehensive financial data for {TICKER}. Please check the ticker symbol or try again later.")

        # ================================+
        # EXTRACT FINANCIALS (MODIFIED)   |
        # ================================+
        # Extract historical data for the specified number of years
        # Ensure we have enough data, otherwise use available years
        num_financial_years = min(HISTORY_YEARS, financials.shape[1])
        num_cashflow_years = min(HISTORY_YEARS, cashflow.shape[1])

        hist_revenue = financials.loc["Total Revenue"].iloc[:num_financial_years]
        hist_ebit = financials.loc["EBIT"].iloc[:num_financial_years]

        depreciation_key = "Depreciation And Amortization"
        capex_key = "Capital Expenditure"
        wc_key = "Change In Working Capital"

        hist_depreciation = cashflow.loc[depreciation_key].iloc[:num_cashflow_years].fillna(0)
        hist_capex = cashflow.loc[capex_key].iloc[:num_cashflow_years].fillna(0)
        hist_change_wc = cashflow.loc[wc_key].iloc[:num_cashflow_years].fillna(0)

        tax_rate = info.get("effectiveTaxRate", 0.21)

        # Current year data for non-ratio metrics
        revenue = financials.loc["Total Revenue"].iloc[0]
        ebit = financials.loc["EBIT"].iloc[0]
        depreciation = hist_depreciation.iloc[0]
        capex = hist_capex.iloc[0]
        change_wc = hist_change_wc.iloc[0]

        cash = balance_sheet.loc["Cash And Cash Equivalents"].iloc[0]
        total_debt = balance_sheet.loc["Total Debt"].iloc[0]
        shares_outstanding = info["sharesOutstanding"]
        beta = info["beta"]
        market_cap = info["marketCap"]

        current_price = info.get("currentPrice")
        company_name = info.get("longName")

        if not all([current_price, company_name, shares_outstanding, beta, market_cap, revenue, ebit, cash, total_debt]):
             return render_template('error.html', message=f"Missing essential financial data for {TICKER} from Yahoo Finance.")

        # ================================+
        # BASE METRICS (MODIFIED)         |
        # ================================+
        # Calculate historical ratios and then average them

        # Ensure revenue is not zero to avoid division by zero
        hist_revenue_safe = hist_revenue.replace(0, np.nan)

        # EBIT Margin
        hist_ebit_margins = hist_ebit / hist_revenue_safe
        ebit_margin = hist_ebit_margins.mean()

        # Depreciation as % of Revenue
        hist_dep_pct = hist_depreciation / hist_revenue_safe
        dep_pct = hist_dep_pct.mean()

        # Capex as % of Revenue
        hist_capex_pct = hist_capex / hist_revenue_safe
        capex_pct = hist_capex_pct.mean()

        # Change in Working Capital as % of Revenue
        hist_wc_pct = hist_change_wc / hist_revenue_safe
        wc_pct = hist_wc_pct.mean()

        # Handle potential NaN results if all historical revenues were zero or missing
        ebit_margin = ebit_margin if pd.notna(ebit_margin) else (ebit / revenue)
        dep_pct = dep_pct if pd.notna(dep_pct) else (depreciation / revenue)
        capex_pct = capex_pct if pd.notna(capex_pct) else (capex / revenue)
        wc_pct = wc_pct if pd.notna(wc_pct) else (change_wc / revenue)

        cost_of_equity = RISK_FREE_RATE + beta * (MARKET_RETURN - RISK_FREE_RATE)
        cost_of_debt = 0.05 * (1 - tax_rate)

        total_capital = market_cap + total_debt

        base_wacc = (
            (market_cap / total_capital) * cost_of_equity +
            (total_debt / total_capital) * cost_of_debt
        )

        # ================================+
        # MONTE CARLO SIMULATION          |
        # ================================+
        values = []
        wacc_simulated = []

        for i in range(SIMULATIONS):
            growth = np.random.normal(BASE_REVENUE_GROWTH, REVENUE_GROWTH_STD)
            terminal_growth = np.random.normal(BASE_TERMINAL_GROWTH, TERMINAL_GROWTH_STD)
            wacc = base_wacc + np.random.normal(BASE_WACC_SPREAD, WACC_STD)

            # Safety constraints
            growth = max(growth, -0.05)
            terminal_growth = min(terminal_growth, wacc - 0.005)
            wacc = max(wacc, terminal_growth + 0.005)

            fcff_list = []

            for year in range(1, YEARS + 1):
                rev_proj = revenue * (1 + growth) ** year
                ebit_proj = rev_proj * ebit_margin
                nopat = ebit_proj * (1 - tax_rate)
                dep = rev_proj * dep_pct
                cap = rev_proj * capex_pct
                wc = rev_proj * wc_pct
                fcff = nopat + dep - cap - wc
                fcff_list.append(fcff)

            terminal_fcf = fcff_list[-1] * (1 + terminal_growth)
            terminal_value = terminal_fcf / (wacc - terminal_growth)

            discounted_fcffs = sum([
                fcff_val / ((1 + wacc) ** (idx + 1))
                for idx, fcff_val in enumerate(fcff_list)
            ])

            discounted_terminal = terminal_value / ((1 + wacc) ** YEARS)

            enterprise_value = discounted_fcffs + discounted_terminal
            equity_value = enterprise_value + cash - total_debt
            intrinsic_value = equity_value / shares_outstanding

            values.append(intrinsic_value)
            wacc_simulated.append(wacc)

        values = np.array(values)
        wacc_simulated = np.array(wacc_simulated)

        # ================================+
        # RESULTS                         |
        # ================================+
        mean_value = values.mean()
        median_value = np.median(values)
        percentile_10 = np.percentile(values, 10)
        percentile_25 = np.percentile(values, 25)
        percentile_75 = np.percentile(values, 75)
        percentile_90 = np.percentile(values, 90)

        correlation = np.corrcoef(wacc_simulated, values)[0, 1]

        # ================================+
        # SENSITIVITY ANALYSIS            |
        # ================================+
        growth_rates_sa = np.linspace(0.02, 0.10, 9)
        wacc_min_sa = max(0.05, base_wacc - 0.02)
        wacc_max_sa = base_wacc + 0.02
        wacc_rates_sa = np.linspace(wacc_min_sa, wacc_max_sa, 9)

        sensitivity_matrix = []

        for growth_sa in growth_rates_sa:
            row_values = []
            for wacc_sa in wacc_rates_sa:
                terminal_growth_sens = min(BASE_TERMINAL_GROWTH, wacc_sa - 0.005)
                current_wacc_sa = max(wacc_sa, terminal_growth_sens + 0.005)

                fcff_list_sens = []
                for year_sa in range(1, YEARS + 1):
                    rev_proj_sa = revenue * (1 + growth_sa) ** year_sa
                    ebit_proj_sa = rev_proj_sa * ebit_margin
                    nopat_sa = ebit_proj_sa * (1 - tax_rate)
                    dep_sa = rev_proj_sa * dep_pct
                    cap_sa = rev_proj_sa * capex_pct
                    wc_sa = rev_proj_sa * wc_pct
                    fcff_sa = nopat_sa + dep_sa - cap_sa - wc_sa
                    fcff_list_sens.append(fcff_sa)

                terminal_fcf_sa = fcff_list_sens[-1] * (1 + terminal_growth_sens)
                terminal_value_sa = terminal_fcf_sa / (current_wacc_sa - terminal_growth_sens)

                discounted_fcffs_sa = sum([
                    fcff_val_sa / ((1 + current_wacc_sa) ** (idx_sa + 1))
                    for idx_sa, fcff_val_sa in enumerate(fcff_list_sens)
                ])

                discounted_terminal_sa = terminal_value_sa / ((1 + current_wacc_sa) ** YEARS)

                enterprise_value_sa = discounted_fcffs_sa + discounted_terminal_sa
                equity_value_sa = enterprise_value_sa + cash - total_debt
                intrinsic_value_sa = equity_value_sa / shares_outstanding

                row_values.append(intrinsic_value_sa)
            sensitivity_matrix.append(row_values)

        sensitivity_matrix = np.array(sensitivity_matrix)


        # ================================+
        # PLOT DISTRIBUTION               |
        # ================================+
        plt.style.use('dark_background')
        plt.rcParams['font.family'] = 'sans-serif'
        fig_dist, ax_dist = plt.subplots(figsize=(10, 6))

        min_val = values.min()
        max_val = values.max()
        range_val = max_val - min_val
        buffer = range_val * 0.05

        num_bins = 75
        bins = np.linspace(min_val - buffer, max_val + buffer, num_bins)

        undervalued = values[values > current_price]
        overvalued = values[values <= current_price]

        ax_dist.hist(undervalued, bins=bins, color='green', label='Undervalued (Intrinsic Value > Current Price)')
        ax_dist.hist(overvalued, bins=bins, color='red', label='Overvalued (Intrinsic Value \u2264 Current Price)')
        ax_dist.axvline(current_price, color='white', linestyle='--', label='Current Price')
        ax_dist.set_title(f"Monte Carlo DCF Distribution \u2013 {company_name}", color='white')
        ax_dist.set_xlabel("Intrinsic Value per Share", color='white')
        ax_dist.set_ylabel("Frequency", color='white')
        ax_dist.tick_params(axis='x', colors='white')
        ax_dist.tick_params(axis='y', colors='white')
        ax_dist.legend(facecolor='black', edgecolor='white', labelcolor='white', fontsize='small')
        ax_dist.set_xlim(min_val - buffer, max_val + buffer)

        buf_dist = io.BytesIO()
        fig_dist.savefig(buf_dist, format='png', bbox_inches='tight')
        plt.close(fig_dist)
        dist_plot_url = base64.b64encode(buf_dist.getvalue()).decode('utf-8')
        print(f"Distribution Plot URL Length: {len(dist_plot_url)}") # <<< ADDED print

        # ================================+
        # PLOT CORRELATION                |
        # ================================+
        fig_corr, ax_corr = plt.subplots(figsize=(10, 6))
        ax_corr.scatter(wacc_simulated, values, alpha=0.3, color='green')
        ax_corr.set_title(f"WACC vs. Intrinsic Value per Share \u2013 {company_name}", color='white')
        ax_corr.set_xlabel("Simulated WACC", color='white')
        ax_corr.set_ylabel("Intrinsic Value per Share", color='white')
        ax_corr.grid(True, color='white', linestyle='--')
        ax_corr.tick_params(axis='x', colors='white')
        ax_corr.tick_params(axis='y', colors='white')

        buf_corr = io.BytesIO()
        fig_corr.savefig(buf_corr, format='png', bbox_inches='tight')
        plt.close(fig_corr)
        corr_plot_url = base64.b64encode(buf_corr.getvalue()).decode('utf-8')
        print(f"Correlation Plot URL Length: {len(corr_plot_url)}") # <<< ADDED print

        # ================================+
        # PLOT SENSITIVITY ANALYSIS       |
        # ================================+
        fig_sens, ax_sens = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            sensitivity_matrix,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            xticklabels=[f"{w:.2%}" for w in wacc_rates_sa],
            yticklabels=[f"{g:.2%}" for g in growth_rates_sa],
            ax=ax_sens
        )
        ax_sens.set_title(f"Sensitivity Analysis: Intrinsic Value per Share ({company_name})\n(Revenue Growth vs. WACC)", color='white')
        ax_sens.set_xlabel("WACC", color='white')
        ax_sens.set_ylabel("Base Revenue Growth", color='white')
        ax_sens.tick_params(axis='x', colors='white', rotation=45)
        ax_sens.tick_params(axis='y', colors='white', rotation=0)
        plt.tight_layout()

        buf_sens = io.BytesIO()
        fig_sens.savefig(buf_sens, format='png', bbox_inches='tight')
        plt.close(fig_sens)
        sens_plot_url = base64.b64encode(buf_sens.getvalue()).decode('utf-8')
        print(f"Sensitivity Plot URL Length: {len(sens_plot_url)}") # <<< ADDED print


        return render_template('results.html',
                               ticker=TICKER,
                               company_name=company_name,
                               current_price=f"{current_price:.2f}",
                               mean_value=f"{mean_value:.2f}",
                               median_value=f"{median_value:.2f}",
                               percentile_10=f"{percentile_10:.2f}",
                               percentile_25=f"{percentile_25:.2f}",
                               percentile_75=f"{percentile_75:.2f}",
                               percentile_90=f"{percentile_90:.2f}",
                               correlation=f"{correlation:.4f}",
                               dist_plot_url=dist_plot_url,
                               corr_plot_url=corr_plot_url,
                               sens_plot_url=sens_plot_url,
                               growth_rates_sa=[f'{g:.2%}' for g in growth_rates_sa],
                               wacc_rates_sa=[f'{w:.2%}' for w in wacc_rates_sa],
                               sensitivity_matrix=sensitivity_matrix.tolist())

    except Exception as e:
        print(f"An error occurred during DCF calculation: {e}")
        return render_template('error.html', message=str(e))

if __name__ == '__main__':
    app.run(debug=True)