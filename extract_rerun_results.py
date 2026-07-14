import os
import re
import statistics

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, 'eval', 'strict', 'results')

TAGS = {
    789: 'hf_model',
    42: 'hf_model_seed42',
    123: 'hf_model_seed123',
    456: 'hf_model_seed456',
    2024: 'hf_model_seed2024',
}


def read_report(tag, *parts):
    path = os.path.join(RESULTS, tag, 'main', 'zero_shot', 'causal', *parts, 'best_temperature_report.txt')
    with open(path) as f:
        return f.read()


def avg_accuracy(text):
    m = re.search(r"### AVERAGE ACCURACY\s*\n([\d.]+)", text)
    return float(m.group(1))


def uid_value(text, key):
    m = re.search(rf"^{re.escape(key)}:\s*([\d.]+)", text, re.MULTILINE)
    return float(m.group(1))


def mean_std(vals):
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


results = {}
for seed, tag in TAGS.items():
    blimp = avg_accuracy(read_report(tag, 'blimp', 'blimp_filtered'))
    blimp_supp = avg_accuracy(read_report(tag, 'blimp', 'supplement_filtered'))
    comps_txt = read_report(tag, 'comps', 'comps')
    comps_base = uid_value(comps_txt, 'base')
    wugs = uid_value(comps_txt, 'wugs')
    wugs_before = uid_value(comps_txt, 'wugs_dist_before')
    wugs_between = uid_value(comps_txt, 'wugs_dist_in_between')
    wugs_avg = (wugs + wugs_before + wugs_between) / 3
    ewok = avg_accuracy(read_report(tag, 'ewok', 'ewok_filtered'))
    entity = avg_accuracy(read_report(tag, 'entity_tracking', 'entity_tracking'))
    piqa_nonparallel = avg_accuracy(read_report(tag, 'global_piqa_nonparallel', 'global_piqa_nonparallel'))
    piqa_parallel = avg_accuracy(read_report(tag, 'global_piqa_parallel', 'global_piqa_parallel'))

    reading_path = os.path.join(RESULTS, tag, 'main', 'zero_shot', 'causal', 'reading', 'report.txt')
    with open(reading_path) as f:
        reading_txt = f.read()
    eye = float(re.search(r"EYE TRACKING SCORE:\s*([-\d.]+)", reading_txt).group(1))
    selfpaced = float(re.search(r"SELF-PACED READING SCORE:\s*([-\d.]+)", reading_txt).group(1))

    results[seed] = dict(blimp=blimp, blimp_supp=blimp_supp, comps_base=comps_base,
                          wugs=wugs_avg, ewok=ewok, entity=entity,
                          piqa_nonparallel=piqa_nonparallel, piqa_parallel=piqa_parallel,
                          eye=eye, selfpaced=selfpaced)

print(f"{'seed':>6} {'blimp':>7} {'blimp_s':>8} {'comps':>7} {'wugs':>7} {'ewok':>7} {'entity':>8} {'piqa_np':>8} {'piqa_p':>7} {'eye':>6} {'selfp':>6}")
for seed, r in results.items():
    print(f"{seed:>6} {r['blimp']:>7.2f} {r['blimp_supp']:>8.2f} {r['comps_base']:>7.2f} {r['wugs']:>7.2f} {r['ewok']:>7.2f} {r['entity']:>8.2f} {r['piqa_nonparallel']:>8.2f} {r['piqa_parallel']:>7.2f} {r['eye']:>6.2f} {r['selfpaced']:>6.2f}")

print()
print("=== MEAN ± STD (n=5) ===")
for key in ['blimp', 'blimp_supp', 'comps_base', 'wugs', 'ewok', 'entity', 'piqa_nonparallel', 'piqa_parallel', 'eye', 'selfpaced']:
    vals = [results[s][key] for s in TAGS]
    m, sd = mean_std(vals)
    print(f"{key:>16}: {m:.2f} ± {sd:.2f}")
