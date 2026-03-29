#!/usr/bin/env python3
"""em_cluster - EM for Gaussian Mixture Models."""
import sys, argparse, math, random, json

def gaussian_pdf(x, mu, sigma):
    if sigma < 1e-10: return 1e-10
    return math.exp(-0.5*((x-mu)/sigma)**2) / (sigma * math.sqrt(2*math.pi))

class GMM:
    def __init__(self, k=2):
        self.k = k; self.means = []; self.stds = []; self.weights = []
    def fit(self, data, max_iter=100, tol=1e-6):
        n = len(data); self.means = [data[i*n//self.k] for i in range(self.k)]
        self.stds = [max(1e-3, (max(data)-min(data))/self.k)] * self.k
        self.weights = [1/self.k]*self.k
        prev_ll = -float("inf")
        for it in range(max_iter):
            # E-step
            resp = []
            for x in data:
                r = [self.weights[j]*gaussian_pdf(x, self.means[j], self.stds[j]) for j in range(self.k)]
                s = sum(r) or 1e-30
                resp.append([ri/s for ri in r])
            # M-step
            for j in range(self.k):
                nj = sum(resp[i][j] for i in range(n))
                if nj < 1e-10: continue
                self.weights[j] = nj/n
                self.means[j] = sum(resp[i][j]*data[i] for i in range(n))/nj
                self.stds[j] = max(1e-3, math.sqrt(sum(resp[i][j]*(data[i]-self.means[j])**2 for i in range(n))/nj))
            ll = sum(math.log(max(1e-300, sum(self.weights[j]*gaussian_pdf(data[i], self.means[j], self.stds[j]) for j in range(self.k)))) for i in range(n))
            if abs(ll - prev_ll) < tol: break
            prev_ll = ll
        return self
    def predict(self, data):
        labels = []
        for x in data:
            r = [self.weights[j]*gaussian_pdf(x, self.means[j], self.stds[j]) for j in range(self.k)]
            labels.append(r.index(max(r)))
        return labels
    def bic(self, data):
        n = len(data); p = 3*self.k - 1
        ll = sum(math.log(max(1e-300, sum(self.weights[j]*gaussian_pdf(x, self.means[j], self.stds[j]) for j in range(self.k)))) for x in data)
        return p*math.log(n) - 2*ll
    def summary(self):
        return [{"mean": round(m,3), "std": round(s,3), "weight": round(w,3)} for m,s,w in zip(self.means, self.stds, self.weights)]

def main():
    p = argparse.ArgumentParser(description="EM Gaussian Mixture Model")
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    if args.demo:
        random.seed(42)
        data = [random.gauss(-3,1) for _ in range(200)] + [random.gauss(3,0.5) for _ in range(150)] + [random.gauss(8,1.5) for _ in range(100)]
        random.shuffle(data)
        print("=== BIC Model Selection ===")
        for k in range(1, 6):
            g = GMM(k).fit(data)
            print(f"  k={k}: BIC={g.bic(data):.1f} {g.summary()}")
        best = GMM(3).fit(data)
        labels = best.predict(data)
        counts = [labels.count(i) for i in range(3)]
        print(f"\nBest (k=3) cluster sizes: {counts}")
    else: p.print_help()
if __name__ == "__main__": main()
