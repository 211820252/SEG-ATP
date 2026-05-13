import json
import os
from typing import List, Tuple, Dict, Optional, Set

class Color:
    GREEN = '\033[92m'
    RED = '\033[91m'
    CYAN = '\033[96m'
    YELLOW = '\033[93m'
    BOLD = '\033[1m'
    END = '\033[0m'

def get_prover_clazz(algo_str: str):
    if algo_str == "best_first":
        from eval.algo.best_first_prover import BestFirstProver
        return BestFirstProver
    elif algo_str == "seg_best_first":
        from eval.algo.seg_best_first_prover import SegBestFirstProver
        return SegBestFirstProver
    elif algo_str == "internlm_bfs":
        from eval.algo.internlm_bfs_prover import InternLMBFSProver
        return InternLMBFSProver
    elif algo_str == "internlm_goal_rollout_best_first":
        from eval.algo.internlm_goal_rollout_best_first_prover import InternLMGoalRolloutBestFirstProver
        return InternLMGoalRolloutBestFirstProver
    elif algo_str == "goal_rollout_best_first":
        from eval.algo.goal_rollout_best_first_prover import GoalRolloutBestFirstProver
        return GoalRolloutBestFirstProver
    elif algo_str == "wholeproof":
        from eval.algo.wholeproof_prover import WholeProofProver
        return WholeProofProver
    else:
        raise ValueError(f"Invalid algorithm: {algo_str}")

def get_client_url(host: str, port: int) -> str:
    if host == '0.0.0.0' or host == 'localhost' or host == '127.0.0.1':
        return f'http://localhost:{port}'
    else:
        return f'http://{host}:{port}'

minif2f_test_always_solved: Set[str] = {
    "algebra_sqineq_at2malt1",
    "aime_1989_p8",
    "aime_1983_p2",
    "algebra_sqineq_unitcircatbpamblt1",
    "amc12a_2002_p6",
    "algebra_absxm1pabsxpabsxp1eqxp2_0leqxleq1",
    "amc12_2000_p6",
    "algebra_sqineq_unitcircatbpabsamblt1",
    "algebra_9onxpypzleqsum2onxpy",
    "aime_1990_p4",
    "algebra_apbpceq2_abpbcpcaeq1_aleq1on3anbleq1ancleq4on3",
    "amc12a_2013_p4",
    "algebra_absapbon1pabsapbleqsumabsaon1pabsa",
    "amc12a_2021_p3",
    "algebra_bleqa_apbon2msqrtableqambsqon8b",
    "amc12a_2021_p9",
    "algebra_2varlineareq_fp3zeq11_3tfm1m5zeqn68_feqn10_zeq7",
    "algebra_amgm_sumasqdivbgeqsuma",
    "amc12b_2002_p2",
    "amc12b_2002_p7",
    "amc12b_2020_p2",
    "amc12b_2002_p19",
    "amc12b_2020_p13",
    "amc12b_2021_p4",
    "amc12b_2021_p9",
    "imo_1964_p2",
    "induction_1pxpownlt1pnx",
    "induction_12dvd4expnp1p20",
    "imo_1983_p6",
    "mathd_algebra_24",
    "mathd_algebra_33",
    "mathd_algebra_44",
    "mathd_algebra_80",
    "mathd_algebra_107",
    "mathd_algebra_113",
    "mathd_algebra_125",
    "mathd_algebra_129",
    "mathd_algebra_137",
    "mathd_algebra_139",
    "mathd_algebra_141",
    "mathd_algebra_142",
    "mathd_algebra_143",
    "mathd_algebra_148",
    "mathd_algebra_153",
    "mathd_algebra_160",
    "mathd_algebra_171",
    "mathd_algebra_176",
    "mathd_algebra_158",
    "mathd_algebra_156",
    "mathd_algebra_188",
    "mathd_algebra_209",
    "mathd_algebra_263",
    "mathd_algebra_246",
    "mathd_algebra_270",
    "mathd_algebra_275",
    "mathd_algebra_296",
    "mathd_algebra_302",
    "mathd_algebra_304",
    "mathd_algebra_313",
    "mathd_algebra_314",
    "mathd_algebra_329",
    "mathd_algebra_338",
    "mathd_algebra_342",
    "mathd_algebra_346",
    "mathd_algebra_354",
    "mathd_algebra_359",
    "mathd_algebra_293",
    "mathd_algebra_388",
    "mathd_algebra_398",
    "mathd_algebra_400",
    "mathd_algebra_412",
    "mathd_algebra_419",
    "mathd_algebra_427",
    "mathd_algebra_432",
    "mathd_algebra_440",
    "mathd_algebra_441",
    "mathd_algebra_478",
    "mathd_algebra_452",
    "mathd_algebra_484",
    "mathd_algebra_513",
    "mathd_numbertheory_3",
    "mathd_numbertheory_12",
    "mathd_numbertheory_34",
    "mathd_numbertheory_66",
    "mathd_numbertheory_85",
    "mathd_numbertheory_99",
    "mathd_numbertheory_127",
    "mathd_numbertheory_135",
    "mathd_numbertheory_150",
    "mathd_numbertheory_175",
    "mathd_numbertheory_185",
    "mathd_numbertheory_207",
    "mathd_numbertheory_212",
    "mathd_numbertheory_222",
    "mathd_numbertheory_229",
    "mathd_numbertheory_233",
    "mathd_numbertheory_234",
    "mathd_numbertheory_235",
    "mathd_numbertheory_237",
    "mathd_numbertheory_239",
    "mathd_numbertheory_247",
    "mathd_numbertheory_254",
    "mathd_numbertheory_293",
    "mathd_numbertheory_299",
    "mathd_numbertheory_320",
    "mathd_numbertheory_321",
    "mathd_numbertheory_328",
    "mathd_numbertheory_341",
    "mathd_numbertheory_342",
    "mathd_numbertheory_343",
    "mathd_numbertheory_345",
    "mathd_numbertheory_353",
    "mathd_numbertheory_427",
    "mathd_numbertheory_430",
    "mathd_numbertheory_447",
    "mathd_numbertheory_457",
    "mathd_numbertheory_517",
    "mathd_numbertheory_551",
    "mathd_numbertheory_559",
    "mathd_numbertheory_582",
    "mathd_numbertheory_618",
    "mathd_numbertheory_728",
    "mathd_numbertheory_765",
    "mathd_numbertheory_769",
    "mathd_numbertheory_1124",
    "numbertheory_aoddbdiv4asqpbsqmod8eq1",
    "numbertheory_x5neqy2p4"
}

minif2f_test_never_solved: Set[str] = {
    "algebra_amgm_sum1toneqn_prod1tonleq1",
    "amc12a_2008_p25",
    "algebra_sum1onsqrt2to1onsqrt10000lt198",
    "amc12a_2009_p7",
    "aime_1983_p3",
    "aime_1984_p7",
    "aime_1988_p8",
    "aime_1984_p1",
    "aime_1991_p9",
    "aime_1995_p7",
    "aime_1994_p3",
    "aime_1999_p11",
    "algebra_abpbcpcageq3_sumaonsqrtapbgeq3onsqrt2",
    "algebra_apbmpcneq0_aeq0anbeq0anceq0",
    "algebra_cubrtrp1oncubrtreq3_rcubp1onrcubeq5778",
    "algebra_ineq_nto1onlt2m1on",
    "algebra_others_exirrpowirrrat",
    "amc12a_2003_p23",
    "amc12a_2019_p12",
    "amc12a_2020_p4",
    "amc12a_2020_p9",
    "amc12a_2020_p10",
    "amc12a_2020_p15",
    "amc12a_2020_p25",
    "amc12a_2021_p8",
    "amc12a_2021_p12",
    "amc12a_2021_p19",
    "amc12a_2021_p22",
    "amc12a_2021_p25",
    "amc12b_2002_p4",
    "amc12b_2020_p21",
    "amc12b_2021_p1",
    "amc12b_2021_p13",
    "amc12b_2021_p18",
    "imo_1963_p5",
    "imo_1965_p2",
    "imo_1968_p5_1",
    "imo_1969_p2",
    "imo_1977_p6",
    "imo_1982_p1",
    "imo_1974_p3",
    "imo_1981_p6",
    "imo_1985_p6",
    "imo_1984_p6",
    "imo_1992_p1",
    "imo_1997_p5",
    "imo_2001_p6",
    "imo_2019_p1",
    "imosl_2007_algebra_p6",
    "mathd_algebra_17",
    "mathd_algebra_289",
    "mathd_algebra_320",
    "mathd_algebra_459",
    "mathd_numbertheory_451",
    "mathd_numbertheory_483",
    "mathd_numbertheory_495",
    "mathd_numbertheory_552",
    "mathd_numbertheory_764",
    "numbertheory_2pownm1prime_nprime",
    "numbertheory_3pow2pownm1mod2pownp3eq2pownp2",
    "numbertheory_exk2powkeqapb2mulbpa2_aeq1",
    "numbertheory_fxeq4powxp6powxp9powx_f2powmdvdf2pown"
}

def get_minif2f_test_theorem_difficulty(theorem_name: str) -> str:
    if theorem_name in minif2f_test_always_solved:
        return "easy"
    elif theorem_name in minif2f_test_never_solved:
        return "hard"
    else:
        return "medium"
    
