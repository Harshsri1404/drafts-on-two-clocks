# Colab runbook (T4)
Runtime -> Change runtime type -> T4 GPU, then:
```

!git clone https://github.com/Harshsri1404/drafts-on-two-clocks repo
%cd repo
!python reproduce.py
```
Optional diagnostic:
```
!python benchmark/setup_t4.py
!pip -q install -r requirements.txt -r benchmark/requirements.txt
!python benchmark/prepare_inputs.py --out public-inputs.json
!python -m bench.diagnose_t4 --inputs public-inputs.json --workloads public-workloads.json
```
