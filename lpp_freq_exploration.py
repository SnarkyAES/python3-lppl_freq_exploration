# ============================================================
# LPPL FREQUENCY EXPLORATION v3 - OTTIMIZZATO
# ============================================================
# Ottimizzazioni:
# - Modello completamente vettorizzato (numpy broadcasting)
# - Parallelismo a livello di combinazioni (multiprocessing Pool)
# - DE single-thread per evitare overhead
# - Pre-calcolo arrays per evitare allocazioni ripetute
#
# Uso: python3 lppl_freq_exploration_v3.py -r 0|1|2|3
# ============================================================

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from itertools import combinations
from multiprocessing import Pool, cpu_count
import argparse
import time
import sys
import os
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURAZIONE GLOBALE
# ============================================================

GENESIS_DATE = pd.Timestamp("2009-01-03")
N_CPUS = cpu_count()

# Frequenze ordinate per periodo (lunghe → corte)
ALL_FREQUENCIES = np.array([
    0.25, 0.286, 0.333, 0.429, 0.5, 0.6, 0.667, 0.75, 0.833, 0.857, 1.0,
    1.167, 1.2, 1.25, 1.333, 1.4, 1.5, 1.6, 1.667, 1.8
])

N_PHASE1_FREQS = 11  # Prime 11 frequenze per Fase 1

# Parametri iniziali per ogni frequenza (ampiezza, damping, fase)
HARMONICS_INIT = {
    0.25: (4.83, 0.21, 311.6), 0.286: (6.32, 0.58, 5.6), 0.333: (3.77, 0.20, 174.4),
    0.429: (5.49, 0.61, 292.0), 0.5: (4.96, 0.34, 356.0), 0.6: (4.81, 0.37, 176.4),
    0.667: (0.01, 0.07, 142.3), 0.75: (2.01, 0.63, 241.8), 0.833: (6.31, 0.50, 60.2),
    0.857: (0.22, 0.10, 137.8), 1.0: (119.7, 0.64, 202.0), 1.167: (6.83, 0.67, 71.6),
    1.2: (16.67, 0.51, 55.7), 1.25: (1.48, 0.50, 2.2), 1.333: (0.43, 0.06, 65.2),
    1.4: (8.84, 0.60, 120.2), 1.5: (0.001, 0.12, 307.9), 1.6: (5.99, 0.75, 262.6),
    1.667: (0.09, 0.10, 177.8), 1.8: (18.88, 0.52, 328.9),
}

# Power Law Santostasi
PL_A = 10**(-17.01)
PL_B = 5.82

STATE_FILE = "lppl_exploration_state.json"

# ============================================================
# DATI GLOBALI (caricati una volta, condivisi tra workers)
# ============================================================

DATA = {}

def load_data():
    """Carica dati BTC una sola volta."""
    global DATA
    
    print("📥 Caricamento dati...")
    
    # Prova CryptoCompare, fallback su file locale
    try:
        import requests
        url = "https://min-api.cryptocompare.com/data/v2/histoday"
        params = {"fsym": "BTC", "tsym": "USD", "limit": 2000, "allData": "true"}
        r = requests.get(url, params=params, timeout=30)
        data = r.json()["Data"]["Data"]
        df = pd.DataFrame(data)
        df['Date'] = pd.to_datetime(df['time'], unit='s')
        df = df.rename(columns={'close': 'Close'})
        df = df[['Date', 'Close']].dropna()
    except:
        # Fallback su file locale
        if os.path.exists("btc_data.csv"):
            df = pd.read_csv("btc_data.csv", parse_dates=['Date'])
        else:
            raise FileNotFoundError("Nessuna fonte dati disponibile!")
    
    # Filtra da 2010-07-17 (primo prezzo affidabile)
    df = df[df['Date'] >= '2010-07-17'].copy()
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calcola giorni dal genesis
    df['Days'] = (df['Date'] - GENESIS_DATE).dt.days
    df['LogPrice'] = np.log10(df['Close'])
    
    # Train/Test split
    train_end = '2022-12-31'
    train = df[df['Date'] <= train_end].copy()
    test = df[df['Date'] > train_end].copy()
    
    # Pre-calcola arrays per velocità
    DATA['df'] = df
    DATA['train'] = train
    DATA['test'] = test
    DATA['t_train'] = train['Days'].values.astype(float)
    DATA['y_train'] = train['LogPrice'].values
    DATA['t_test'] = test['Days'].values.astype(float)
    DATA['y_test'] = test['LogPrice'].values
    DATA['t_full'] = df['Days'].values.astype(float)
    DATA['y_full'] = df['LogPrice'].values
    
    # Power Law baseline
    DATA['pl_train'] = np.log10(PL_A) + PL_B * np.log10(DATA['t_train'])
    DATA['pl_test'] = np.log10(PL_A) + PL_B * np.log10(DATA['t_test'])
    DATA['pl_full'] = np.log10(PL_A) + PL_B * np.log10(DATA['t_full'])
    
    # Residuals (per fitting onde)
    DATA['res_train'] = DATA['y_train'] - DATA['pl_train']
    DATA['res_test'] = DATA['y_test'] - DATA['pl_test']
    DATA['res_full'] = DATA['y_full'] - DATA['pl_full']
    
    print(f"   Caricato: {len(df)} righe")
    print(f"   Train: {train['Date'].min().date()} → {train['Date'].max().date()} ({len(train)})")
    print(f"   Test:  {test['Date'].min().date()} → {test['Date'].max().date()} ({len(test)})")
    
    return DATA

# ============================================================
# MODELLO LPPL PERRENOD (VETTORIZZATO)
# ============================================================

def lppl_model_vectorized(t, freqs, params):
    """
    Modello LPPL multi-frequenza completamente vettorizzato.
    
    params: [A, B, omega] + [amp_i, phase_i per ogni freq]
    
    Formula: wave = Σ A_i * t^(-B) * cos(omega * freq_i * ln(t) + phi_i)
    """
    A_base = params[0]
    B = params[1]  # damping (negativo)
    omega = params[2]
    
    ln_t = np.log(t)
    damping = t ** B  # t^(-|B|) se B negativo
    
    # Somma onde (VETTORIZZATO)
    wave = np.zeros_like(t)
    for i, freq in enumerate(freqs):
        amp = params[3 + 2*i]
        phi = params[4 + 2*i]
        wave += amp * damping * np.cos(omega * freq * ln_t + phi)
    
    return A_base + wave

def compute_metrics(freqs, params, t_train, y_train, t_test, y_test, t_full, y_full, res_train):
    """Calcola metriche R², BIC, RMSE."""
    try:
        # Predizioni
        pred_train = lppl_model_vectorized(t_train, freqs, params)
        pred_test = lppl_model_vectorized(t_test, freqs, params)
        pred_full = lppl_model_vectorized(t_full, freqs, params)
        
        # R² (su residui dalla power law)
        ss_res_train = np.sum((res_train - pred_train) ** 2)
        ss_tot_train = np.sum((res_train - np.mean(res_train)) ** 2)
        r2_train = 1 - ss_res_train / ss_tot_train if ss_tot_train > 0 else 0
        
        # R² test
        res_test = y_test - (np.log10(PL_A) + PL_B * np.log10(t_test))
        pred_test_wave = lppl_model_vectorized(t_test, freqs, params)
        ss_res_test = np.sum((res_test - pred_test_wave) ** 2)
        ss_tot_test = np.sum((res_test - np.mean(res_test)) ** 2)
        r2_test = 1 - ss_res_test / ss_tot_test if ss_tot_test > 0 else 0
        
        # R² full
        res_full = y_full - (np.log10(PL_A) + PL_B * np.log10(t_full))
        pred_full_wave = lppl_model_vectorized(t_full, freqs, params)
        ss_res_full = np.sum((res_full - pred_full_wave) ** 2)
        ss_tot_full = np.sum((res_full - np.mean(res_full)) ** 2)
        r2_full = 1 - ss_res_full / ss_tot_full if ss_tot_full > 0 else 0
        
        # BIC
        n = len(t_train)
        k = len(params)
        mse = ss_res_train / n
        bic = n * np.log(mse + 1e-10) + k * np.log(n)
        
        # RMSE test
        rmse_test = np.sqrt(np.mean((res_test - pred_test_wave) ** 2))
        
        return {
            'r2_train': r2_train,
            'r2_test': r2_test,
            'r2_full': r2_full,
            'bic_train': bic,
            'rmse_test': rmse_test
        }
    except:
        return None

# ============================================================
# OTTIMIZZAZIONE (DE + refinement)
# ============================================================

def optimize_single(args):
    """
    Ottimizza una singola combinazione di frequenze.
    Chiamata da Pool.imap per parallelismo.
    """
    idx, freqs_tuple, de_iter, de_pop = args
    freqs = list(freqs_tuple)
    
    if len(freqs) == 0:
        return None
    
    try:
        # Recupera dati globali
        t_train = DATA['t_train']
        y_train = DATA['y_train']
        res_train = DATA['res_train']
        t_test = DATA['t_test']
        y_test = DATA['y_test']
        t_full = DATA['t_full']
        y_full = DATA['y_full']
        
        n_freqs = len(freqs)
        n_params = 3 + 2 * n_freqs  # A, B, omega + (amp, phi) per freq
        
        # Bounds
        bounds = [
            (-1, 1),       # A_base
            (-0.5, 0.0),   # B (damping)
            (0.5, 2.0),    # omega
        ]
        for f in freqs:
            init = HARMONICS_INIT.get(f, (1.0, 0.3, 180.0))
            bounds.append((0.01, init[0] * 3))  # amplitude
            bounds.append((0, 2 * np.pi))       # phase
        
        # Objective function
        def objective(params):
            pred = lppl_model_vectorized(t_train, freqs, params)
            return np.sum((res_train - pred) ** 2)
        
        # DE optimization (workers=1 per evitare sub-parallelismo!)
        result = differential_evolution(
            objective, bounds,
            maxiter=de_iter, popsize=de_pop,
            seed=42 + idx, polish=True, workers=1
        )
        
        if not result.success:
            return None
        
        params = result.x
        
        # Calcola metriche
        metrics = compute_metrics(freqs, params, t_train, y_train, 
                                  t_test, y_test, t_full, y_full, res_train)
        
        if metrics is None:
            return None
        
        # Proiezioni vs Santostasi
        t_future_10y = DATA['t_full'][-1] + 365 * 10
        t_future_25y = DATA['t_full'][-1] + 365 * 25
        t_future_50y = DATA['t_full'][-1] + 365 * 50
        
        def project_price(t):
            pl = np.log10(PL_A) + PL_B * np.log10(t)
            wave = lppl_model_vectorized(np.array([t]), freqs, params)[0]
            return 10 ** (pl + wave)
        
        def santostasi_price(t):
            return PL_A * (t ** PL_B)
        
        price_10y = project_price(t_future_10y)
        price_25y = project_price(t_future_25y)
        price_50y = project_price(t_future_50y)
        
        sant_10y = santostasi_price(t_future_10y)
        sant_25y = santostasi_price(t_future_25y)
        sant_50y = santostasi_price(t_future_50y)
        
        return {
            'freqs': freqs,
            'n_freq': n_freqs,
            'params': list(params),
            'A': params[0],
            'B': params[1],
            'omega': params[2],
            **metrics,
            'ratio_10y': price_10y / sant_10y if sant_10y > 0 else 0,
            'ratio_25y': price_25y / sant_25y if sant_25y > 0 else 0,
            'ratio_50y': price_50y / sant_50y if sant_50y > 0 else 0,
        }
        
    except Exception as e:
        return None

# ============================================================
# ESPLORAZIONE PARALLELA
# ============================================================

def explore_parallel(all_combos, de_iter, de_pop, prefix=""):
    """
    Esplora combinazioni in parallelo usando Pool.imap.
    """
    n_combos = len(all_combos)
    print(f"   🚀 Parallel processing: {N_CPUS} workers")
    
    # Prepara tasks
    tasks = [(i, tuple(combo), de_iter, de_pop) for i, combo in enumerate(all_combos)]
    
    results = []
    n_valid = 0
    n_error = 0
    start_time = time.time()
    
    with Pool(N_CPUS) as pool:
        for i, result in enumerate(pool.imap(optimize_single, tasks)):
            # Progress
            elapsed = time.time() - start_time
            if elapsed > 0:
                speed = (i + 1) / elapsed
                eta = (n_combos - i - 1) / speed if speed > 0 else 0
            else:
                eta = 0
            
            pct = (i + 1) / n_combos * 100
            bar_len = 25
            filled = int(bar_len * (i + 1) / n_combos)
            bar = "█" * filled + "░" * (bar_len - filled)
            
            if result is not None:
                results.append(result)
                n_valid += 1
            else:
                n_error += 1
            
            eta_str = f"{eta/60:.1f}m" if eta > 60 else f"{eta:.0f}s"
            sys.stdout.write(f"\r   {prefix}[{bar}] {i+1}/{n_combos} ({pct:.0f}%) ETA:{eta_str} ✓{n_valid} ✗{n_error}    ")
            sys.stdout.flush()
    
    print()  # Newline
    
    elapsed = time.time() - start_time
    print(f"   ⏱️  Tempo: {elapsed/60:.1f} min")
    print(f"   Valide: {n_valid}/{n_combos}")
    
    return results

# ============================================================
# SCORING E RANKING
# ============================================================

def normalize_and_score(results):
    """Calcola score finale normalizzato."""
    if len(results) == 0:
        return results
    
    bics = [r['bic_train'] for r in results]
    rmses = [r['rmse_test'] for r in results]
    ratios = [abs(r['ratio_50y'] - 1) for r in results]  # Distanza da 1x
    n_freqs = [r['n_freq'] for r in results]
    
    def normalize(vals):
        min_v, max_v = min(vals), max(vals)
        if max_v - min_v < 1e-10:
            return [0.5] * len(vals)
        return [(v - min_v) / (max_v - min_v) for v in vals]
    
    bics_norm = normalize(bics)
    rmses_norm = normalize(rmses)
    ratios_norm = normalize(ratios)
    
    for i, r in enumerate(results):
        r['final_score'] = (
            0.40 * bics_norm[i] +      # BIC basso = buono
            0.30 * rmses_norm[i] +     # RMSE basso = buono
            0.20 * ratios_norm[i] +    # Ratio vicino a 1 = buono
            0.10 * (n_freqs[i] * 0.05) # Penalità complessità
        )
    
    results.sort(key=lambda x: x['final_score'])
    return results

def save_phase_results(results, phase_num):
    """Salva risultati fase."""
    filename = f"lppl_exploration_phase{phase_num}_results.json"
    
    with open(filename, 'w') as f:
        json.dump({
            'phase': phase_num,
            'n_results': len(results),
            'timestamp': time.time(),
            'results': results[:50]
        }, f, indent=2)
    
    if len(results) > 0:
        np.savez(f"lppl_exploration_phase{phase_num}.npz",
                 freqs=results[0]['freqs'],
                 params=np.array(results[0]['params']),
                 r2_train=results[0]['r2_train'],
                 r2_test=results[0]['r2_test'],
                 bic=results[0]['bic_train'])
    
    print(f"   💾 Salvato: {filename}")

def print_top_results(results, phase_num, n=10):
    """Stampa top risultati."""
    print(f"\n   📊 TOP {min(n, len(results))} FASE {phase_num}:")
    print(f"   {'#':<3} {'N':>3} {'R²trn':>8} {'R²tst':>8} {'BIC':>10} {'R10y':>7} {'R50y':>7} {'Score':>7}")
    print(f"   {'-'*62}")
    
    for i, r in enumerate(results[:n]):
        print(f"   {i+1:<3} {r['n_freq']:>3} {r['r2_train']:>8.5f} {r['r2_test']:>8.5f} "
              f"{r['bic_train']:>10.1f} {r['ratio_10y']:>7.2f}x {r['ratio_50y']:>7.2f}x "
              f"{r.get('final_score', 0):>7.4f}")
    
    if len(results) > 0:
        best = results[0]
        print(f"\n   🏆 Best: {best['n_freq']} freq, R²={best['r2_full']:.5f}, B={best['B']:.4f}")
        print(f"      Freqs: {best['freqs']}")

def plot_results(best_result, all_results, phase_num):
    """Genera grafico risultati."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except:
        print("   ⚠️ Matplotlib non disponibile")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('black')
    for ax in axes.flat:
        ax.set_facecolor('black')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        for spine in ax.spines.values():
            spine.set_color('white')
    
    # Panel 1: Fit storico
    ax1 = axes[0, 0]
    df = DATA['df']
    t = DATA['t_full']
    y = DATA['y_full']
    
    pl_pred = np.log10(PL_A) + PL_B * np.log10(t)
    wave_pred = lppl_model_vectorized(t, best_result['freqs'], best_result['params'])
    full_pred = pl_pred + wave_pred
    
    ax1.plot(df['Date'], y, 'w-', lw=0.5, alpha=0.7, label='BTC')
    ax1.plot(df['Date'], pl_pred, 'orange', lw=1, ls='--', alpha=0.7, label='Power Law')
    ax1.plot(df['Date'], full_pred, 'cyan', lw=1.5, label='LPPL Perrenod')
    ax1.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax1.set_ylabel('log₁₀(Price)')
    ax1.set_title(f'Phase {phase_num}: Fit Storico', fontsize=14, fontweight='bold', color='white')
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Proiezione 100 anni
    ax2 = axes[0, 1]
    t_proj = np.arange(t[-1], t[-1] + 365*100, 30)
    pl_proj = np.log10(PL_A) + PL_B * np.log10(t_proj)
    wave_proj = lppl_model_vectorized(t_proj, best_result['freqs'], best_result['params'])
    full_proj = pl_proj + wave_proj
    
    years_proj = 2024 + (t_proj - t[-1]) / 365
    ax2.plot(years_proj, 10**pl_proj, 'orange', lw=2, ls='--', label='Santostasi')
    ax2.plot(years_proj, 10**full_proj, 'cyan', lw=2, label='Perrenod')
    ax2.set_yscale('log')
    ax2.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax2.set_xlabel('Anno')
    ax2.set_ylabel('BTC/USD')
    ax2.set_title('Proiezione 100 Anni', fontsize=14, fontweight='bold', color='white')
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Distribuzione R²
    ax3 = axes[1, 0]
    if len(all_results) > 1:
        r2_tests = [r['r2_test'] for r in all_results]
        ax3.hist(r2_tests, bins=30, color='cyan', alpha=0.7, edgecolor='white')
        ax3.axvline(best_result['r2_test'], color='red', lw=2, label=f"Best: {best_result['r2_test']:.4f}")
        ax3.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax3.set_xlabel('R² Test')
    ax3.set_ylabel('Count')
    ax3.set_title('Distribuzione R² Test', fontsize=14, fontweight='bold', color='white')
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Score vs N freq
    ax4 = axes[1, 1]
    if len(all_results) > 1:
        ns = [r['n_freq'] for r in all_results]
        scores = [r.get('final_score', 0) for r in all_results]
        r2s = [r['r2_test'] for r in all_results]
        scatter = ax4.scatter(ns, scores, c=r2s, cmap='viridis', alpha=0.6, s=20)
        ax4.scatter([best_result['n_freq']], [best_result.get('final_score', 0)],
                    color='red', s=200, marker='*')
        plt.colorbar(scatter, ax=ax4, label='R² test')
    ax4.set_xlabel('N freq')
    ax4.set_ylabel('Score')
    ax4.set_title('Score vs Complessità', fontsize=14, fontweight='bold', color='white')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f'lppl_exploration_phase{phase_num}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()
    
    print(f"   💾 Grafico: {filename}")

# ============================================================
# STATE MANAGEMENT
# ============================================================

def save_state(phase, best_per_phase):
    """Salva stato per resume."""
    state = {'phase': phase, 'timestamp': time.time(), 'best_per_phase': best_per_phase}
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)

def load_state():
    """Carica stato."""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return None

def clear_state():
    """Cancella stato."""
    if os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)

# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='LPPL Frequency Exploration v3')
    parser.add_argument('-r', type=int, default=0, choices=[0, 1, 2, 3],
                        help='Rigorosità: 0=test, 1=fast, 2=medium, 3=full')
    parser.add_argument('--resume', action='store_true', help='Riprendi da checkpoint')
    parser.add_argument('--reset', action='store_true', help='Ricomincia da zero')
    args = parser.parse_args()
    
    configs = {
        0: {'de_iter': 10, 'de_pop': 8, 'name': 'TEST'},
        1: {'de_iter': 50, 'de_pop': 10, 'name': 'FAST'},
        2: {'de_iter': 150, 'de_pop': 12, 'name': 'MEDIUM'},
        3: {'de_iter': 400, 'de_pop': 15, 'name': 'FULL'},
    }
    
    cfg = configs[args.r]
    de_iter = cfg['de_iter']
    de_pop = cfg['de_pop']
    
    print("=" * 70)
    print(f"LPPL FREQUENCY EXPLORATION v3 - {cfg['name']} MODE (OPTIMIZED)")
    print("=" * 70)
    print(f"   DE iterations: {de_iter}")
    print(f"   DE population: {de_pop}")
    print(f"   CPUs: {N_CPUS}")
    
    # Carica dati
    load_data()
    
    # Reset?
    if args.reset:
        clear_state()
        print("\n🔄 Reset")
    
    # Resume?
    state = load_state() if args.resume else None
    start_phase = state['phase'] if state else 1
    best_per_phase = state.get('best_per_phase', {}) if state else {}
    
    total_start = time.time()
    current_results = []
    
    # ========== FASE 1: 11 frequenze base ==========
    if start_phase <= 1:
        print(f"\n{'='*70}")
        print(f"FASE 1: Esplorazione {N_PHASE1_FREQS} frequenze base")
        print(f"{'='*70}")
        
        freq_pool = ALL_FREQUENCIES[:N_PHASE1_FREQS]
        print(f"   Frequenze: {list(freq_pool)}")
        
        # Genera tutte le combinazioni (2^11 - 1 = 2047)
        all_combos = []
        for r in range(1, len(freq_pool) + 1):
            for combo in combinations(freq_pool, r):
                all_combos.append(list(combo))
        
        print(f"   Combinazioni: {len(all_combos)}")
        
        # Esplora in parallelo
        results = explore_parallel(all_combos, de_iter, de_pop, "Phase1: ")
        
        if len(results) > 0:
            results = normalize_and_score(results)
            save_phase_results(results, 1)
            print_top_results(results, 1)
            plot_results(results[0], results, 1)
            best_per_phase['1'] = results[0]
            current_results = results
        else:
            print("   ⚠️ Nessun risultato valido in Fase 1!")
        
        save_state(2, best_per_phase)
    
    # ========== FASI 2-10: Aggiunta incrementale ==========
    for phase_num in range(2, 11):
        if start_phase > phase_num:
            continue
        
        freq_idx = N_PHASE1_FREQS + (phase_num - 2)
        if freq_idx >= len(ALL_FREQUENCIES):
            break
        
        new_freq = ALL_FREQUENCIES[freq_idx]
        
        print(f"\n{'='*70}")
        print(f"FASE {phase_num}: Aggiunta frequenza {new_freq}")
        print(f"{'='*70}")
        
        if len(current_results) == 0:
            # Carica da file se resume
            try:
                with open(f"lppl_exploration_phase{phase_num-1}_results.json", 'r') as f:
                    data = json.load(f)
                    current_results = data['results']
            except:
                print("   ⚠️ Nessun risultato precedente!")
                continue
        
        # Prendi top 10 dalla fase precedente
        top_prev = current_results[:10]
        
        # Per ognuno: con e senza la nuova frequenza
        all_combos = []
        for r in top_prev:
            freqs_base = r['freqs']
            all_combos.append(freqs_base)  # Senza
            all_combos.append(freqs_base + [new_freq])  # Con
        
        print(f"   Combinazioni: {len(all_combos)}")
        
        results = explore_parallel(all_combos, de_iter, de_pop, f"Phase{phase_num}: ")
        
        if len(results) > 0:
            results = normalize_and_score(results)
            save_phase_results(results, phase_num)
            print_top_results(results, phase_num, n=5)
            plot_results(results[0], results, phase_num)
            best_per_phase[str(phase_num)] = results[0]
            current_results = results
        
        save_state(phase_num + 1, best_per_phase)
    
    # ========== RISULTATO FINALE ==========
    print("\n" + "=" * 70)
    print("RISULTATO FINALE")
    print("=" * 70)
    
    if len(current_results) > 0:
        best = current_results[0]
        
        print(f"\n🏆 MIGLIORE COMBINAZIONE:")
        print(f"   Frequenze ({best['n_freq']}): {best['freqs']}")
        print(f"   R² train: {best['r2_train']:.5f}")
        print(f"   R² test:  {best['r2_test']:.5f}")
        print(f"   R² full:  {best['r2_full']:.5f}")
        print(f"   BIC:      {best['bic_train']:.1f}")
        print(f"   A = {best['A']:.6f}")
        print(f"   B = {best['B']:.6f}")
        print(f"   omega = {best['omega']:.6f}")
        
        print(f"\n📈 PROIEZIONI vs SANTOSTASI:")
        print(f"   +10y: {best['ratio_10y']:.2f}x")
        print(f"   +25y: {best['ratio_25y']:.2f}x")
        print(f"   +50y: {best['ratio_50y']:.2f}x")
        
        # Salva risultato finale
        np.savez('lppl_exploration_BEST.npz',
                 freqs=best['freqs'],
                 params=np.array(best['params']),
                 r2_train=best['r2_train'],
                 r2_test=best['r2_test'],
                 r2_full=best['r2_full'],
                 bic=best['bic_train'],
                 ratios=[best['ratio_10y'], best['ratio_25y'], best['ratio_50y']])
        
        with open('lppl_exploration_BEST.json', 'w') as f:
            json.dump(best, f, indent=2)
        
        print(f"\n   💾 Salvato: lppl_exploration_BEST.npz/.json")
        
        # Grafico finale
        plot_results(best, current_results, 'FINAL')
    
    # Pulisci stato (completato con successo)
    clear_state()
    
    total_elapsed = time.time() - total_start
    print(f"\n⏱️  Tempo totale: {total_elapsed/60:.1f} minuti")
    print("=" * 70)
    print("✅ COMPLETATO!")
    print("=" * 70)

if __name__ == "__main__":
    main()
