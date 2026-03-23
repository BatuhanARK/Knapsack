"""
Knapsack Problem: Dynamic Programming vs Genetic Algorithm
Karşılaştırmalı Performans Analizi
"""

import random
import time
import numpy as np
import matplotlib.pyplot as plt
import platform
import psutil
import multiprocessing

# ─────────────────────────────────────────
# Deney Ortamınını Tanımla
# ─────────────────────────────────────────

def print_system_info():
    print("\n=== SYSTEM INFO ===")
    print("OS:", platform.system(), platform.release())
    print("Processor:", platform.processor())
    print("Physical Cores:", psutil.cpu_count(logical=False))
    print("Logical Cores:", psutil.cpu_count(logical=True))
    print("Total RAM (GB):", round(psutil.virtual_memory().total / (1024**3), 2))
    print("Python Version:", platform.python_version())
    print("====================\n")

# ─────────────────────────────────────────
# AŞAMA 1: VERİ ÜRETİMİ
# ─────────────────────────────────────────
def generate_data(n, capacity=None, seed=42):
    """N elemanlı rastgele knapsack verisi üretir."""
    random.seed(seed)
    weights = [random.randint(1, 50) for _ in range(n)]
    values  = [random.randint(1, 100) for _ in range(n)]
    if capacity is None:
        capacity = max(1000, sum(weights) // 3)   # N büyüdükçe kapasiteyi de ölçekle
    return weights, values, capacity


# ─────────────────────────────────────────
# AŞAMA 2: DYNAMIC PROGRAMMING (Exact)
# ─────────────────────────────────────────
def knapsack_dp(weights, values, capacity):
    """
    Klasik 0/1 Knapsack DP.
    Zaman: O(N * W)  |  Alan: O(N * W)
    Büyük N veya W değerlerinde bellek/süre patlar!
    """
    n = len(weights)
    # Büyük tablolar için bellek sınırı kontrolü
    if n * capacity > 50_000_000:
        return None, float('inf')   # Çözülemez → None döndür

    dp = [0] * (capacity + 1)
    for i in range(n):
        for w in range(capacity, weights[i] - 1, -1):
            dp[w] = max(dp[w], dp[w - weights[i]] + values[i])
    return dp[capacity], 0   # (optimum değer, süre)


# ─────────────────────────────────────────
# AŞAMA 3: GENETIC ALGORITHM (Heuristic)
# ─────────────────────────────────────────
def fitness(chromosome, weights, values, capacity):
    total_w = sum(w for g, w in zip(chromosome, weights) if g)
    total_v = sum(v for g, v in zip(chromosome, values)  if g)
    if total_w > capacity:
        # Kapasiteyi aşarsa ağır ceza
        return max(0, total_v - (total_w - capacity) * 10)
    return total_v


def crossover(p1, p2):
    point = random.randint(1, len(p1) - 1)
    return p1[:point] + p2[point:], p2[:point] + p1[point:]


def mutate(chromosome, rate=0.02):
    return [1 - g if random.random() < rate else g for g in chromosome]


def knapsack_ga(weights, values, capacity,
                pop_size=80, generations=200, mutation_rate=0.02):
    n = len(weights)
    
    # İlk popülasyonu geçerli çözümlerle başlat
    def make_valid_chromosome():
        chrom = [0] * n
        indices = list(range(n))
        random.shuffle(indices)
        total_w = 0
        for i in indices:
            if total_w + weights[i] <= capacity:
                chrom[i] = 1
                total_w += weights[i]
        return chrom

    population = [make_valid_chromosome() for _ in range(pop_size)]

    best_value = 0
    for _ in range(generations):
        scored = [(fitness(chromosome, weights, values, capacity), chromosome) 
                  for chromosome in population]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_value = max(best_value, scored[0][0])

        elite_n = pop_size // 5
        elites  = [c for _, c in scored[:elite_n]]

        new_pop = elites[:]
        while len(new_pop) < pop_size:
            p1 = max(random.sample(scored, 5), key=lambda x: x[0])[1]
            p2 = max(random.sample(scored, 5), key=lambda x: x[0])[1]
            c1, c2 = crossover(p1, p2)
            new_pop.extend([mutate(c1, mutation_rate), mutate(c2, mutation_rate)])

        population = new_pop[:pop_size]

    return best_value


# ─────────────────────────────────────────
# AŞAMA 4: DENEY
# ─────────────────────────────────────────
def run_experiments(n_values):
    results = []

    for n in n_values:
        print(f"\n{'='*50}")
        print(f"N = {n} için test ediliyor...")
        weights, values, capacity = generate_data(n)

        # --- DP ---
        t0 = time.time()
        dp_result, _ = knapsack_dp(weights, values, capacity)
        dp_time = time.time() - t0

        if dp_result is None:
            print(f"  DP: Bellek sınırı aşıldı, atlanıyor.")
            dp_time = None

        # --- GA ---
        pop_size    = 80  if n <= 2000 else 50
        generations = 200 if n <= 2000 else 100

        t0 = time.time()
        ga_result = knapsack_ga(weights, values, capacity,
                                pop_size=pop_size,
                                generations=generations)
        ga_time = time.time() - t0

        # Accuracy Gap
        if dp_result and dp_result > 0:
            gap = round((1 - ga_result / dp_result) * 100, 2)
        else:
            gap = None   # DP çalışmadıysa gap hesaplanamaz

        results.append({
            "N": n,
            "DP Süresi (s)": round(dp_time, 4) if dp_time else "N/A",
            "GA Süresi (s)": round(ga_time, 4),
            "DP Sonucu": dp_result if dp_result else "N/A",
            "GA Sonucu": ga_result,
            "Accuracy Gap (%)": gap if gap is not None else "N/A"
        })

        print(f"  DP  → Süre: {dp_time:.4f}s  |  Sonuç: {dp_result}" if dp_time else "  DP  → N/A")
        print(f"  GA  → Süre: {ga_time:.4f}s  |  Sonuç: {ga_result}")
        print(f"  Gap → {gap}%" if gap is not None else "  Gap → N/A")

    return results


# ─────────────────────────────────────────
# AŞAMA 5: GRAFİKLER
# ─────────────────────────────────────────
def plot_results(results):
    ns      = [r["N"] for r in results]
    dp_times = [r["DP Süresi (s)"] if r["DP Süresi (s)"] != "N/A" else None for r in results]
    ga_times = [r["GA Süresi (s)"] for r in results]
    gaps     = [r["Accuracy Gap (%)"] if r["Accuracy Gap (%)"] != "N/A" else None for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Grafik 1: Runtime ---
    ax = axes[0]
    ax.plot(ns, [t if t else np.nan for t in dp_times],
            "o-", color="#e74c3c", linewidth=2, markersize=8, label="Dynamic Programming")
    ax.plot(ns, ga_times,
            "s-", color="#2ecc71", linewidth=2, markersize=8, label="Genetic Algorithm")
    ax.set_title("N vs Çalışma Süresi", fontsize=14, fontweight="bold")
    ax.set_xlabel("Eleman Sayısı (N)")
    ax.set_ylabel("Süre (saniye)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log")

    # --- Grafik 2: Accuracy Gap ---
    ax = axes[1]
    valid_ns   = [n for n, g in zip(ns, gaps) if g is not None]
    valid_gaps = [g for g in gaps if g is not None]
    ax.bar(range(len(valid_ns)), valid_gaps, color="#3498db", edgecolor="black", alpha=0.8)
    ax.set_xticks(range(len(valid_ns)))
    ax.set_xticklabels([str(n) for n in valid_ns])
    ax.set_title("N vs Accuracy Gap (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Eleman Sayısı (N)")
    ax.set_ylabel("Optimumdan Sapma (%)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("knapsack_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nGrafik kaydedildi: knapsack_results.png")


# ─────────────────────────────────────────
# TABLO YAZDIR
# ─────────────────────────────────────────
def print_table(results):
    print("\n" + "="*75)
    print(f"{'N':>8} | {'DP Süresi':>12} | {'GA Süresi':>12} | {'DP Sonucu':>12} | {'GA Sonucu':>12} | {'Gap (%)':>10}")
    print("-"*75)
    for r in results:
        print(f"{r['N']:>8} | {str(r['DP Süresi (s)']):>12} | {str(r['GA Süresi (s)']):>12} | "
              f"{str(r['DP Sonucu']):>12} | {str(r['GA Sonucu']):>12} | {str(r['Accuracy Gap (%)']):>10}")
    print("="*75)


# ─────────────────────────────────────────
# ANA ÇALIŞMA
# ─────────────────────────────────────────
if __name__ == "__main__":
    # Test edilecek N değerleri
    # N=10000 için DP bellek patlar → otomatik atlanır
    N_VALUES = [100, 500, 1000, 2000, 5000, 10000]

    print_system_info()
    results = run_experiments(N_VALUES)
    print_table(results)
    plot_results(results)