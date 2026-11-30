"""
과제3: 오픈소스 LLM(Qwen)과 대화하면서 지금까지 만든 프로그램들을 실행하는 챗봇

- 과제1: 선박 속도에 따른 주기관 연료소비량 선형/비선형 회귀분석
- 과제2: 인공신경망(ANN) 기반 요트 선체 저항 예측
- 과제3: 사용자의 말을 LLM이 이해해서 위 프로그램들을 대신 실행
"""

import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # 도구를 잘 못 고르면 Qwen/Qwen2.5-1.5B-Instruct 로 변경

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# [프로그램 1] 선박 연료소비량 회귀분석 (과제1)
# ============================================================
def find_tanker_csv():
    """tanker.csv 를 '데이터 과제' 폴더 또는 main.py 와 같은 폴더에서 찾는다."""
    candidates = [
        os.path.join(BASE_DIR, "데이터 과제", "tanker.csv"),
        os.path.join(BASE_DIR, "tanker.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("tanker.csv 파일을 찾을 수 없습니다.")


def train_fuel_models():
    df = pd.read_csv(find_tanker_csv(), sep=";")
    X = df[["Speed"]]
    y = df["fuelcons"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    poly_model = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression(),
    )
    poly_model.fit(X_train, y_train)

    scores = {}
    for name, model in [("선형회귀", linear_model), ("2차 다항회귀", poly_model)]:
        pred = model.predict(X_test)
        scores[name] = {
            "R2": r2_score(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "MAE": mean_absolute_error(y_test, pred),
        }
    return linear_model, poly_model, scores


def fuel_predict(speed):
    """선박 속도(knots)로 연료소비량(g/s) 예측"""
    data = pd.DataFrame({"Speed": [float(speed)]})
    lin = linear_model.predict(data)[0]
    poly = poly_model.predict(data)[0]
    return (
        "선박 속도 {:.2f} knots 예측 연료소비량\n"
        "- 선형회귀: {:.2f} g/s\n"
        "- 비선형(2차 다항)회귀: {:.2f} g/s"
    ).format(float(speed), lin, poly)


def fuel_compare():
    """선형회귀와 비선형회귀 성능 비교"""
    lines = ["모델 성능 비교 (테스트 데이터 기준)"]
    for name, s in fuel_scores.items():
        lines.append(
            "- {}: R2={:.4f}, RMSE={:.2f}, MAE={:.2f}".format(
                name, s["R2"], s["RMSE"], s["MAE"]
            )
        )
    return "\n".join(lines)


# ============================================================
# [프로그램 2] 요트 선체저항 ANN (과제2)
# ============================================================
YACHT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00243/yacht_hydrodynamics.data"
YACHT_COLUMNS = ['부력중심위치', '주상계수', '길이/배수량비', '폭/흘수비', '길이/폭비', '프루드수', '선체저항']


def train_ann():
    df = pd.read_csv(YACHT_URL, sep=r'\s+', names=YACHT_COLUMNS)
    X = df.drop('선체저항', axis=1)
    y = df['선체저항']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    r2 = r2_score(y_test, model.predict(X_test_scaled))
    return model, scaler, r2, X.mean()


def ann_predict(froude):
    """프루드수로 선체저항 예측 (나머지 5개 값은 데이터 평균 사용)"""
    row = feature_mean.copy()
    row['프루드수'] = float(froude)
    scaled = ann_scaler.transform(pd.DataFrame([row]))
    pred = ann_model.predict(scaled)[0]
    return "프루드수 {}일 때 예측 선체저항: {:.3f}".format(froude, pred)


def ann_accuracy():
    """ANN 모델 정확도(R2)"""
    return "ANN 모델 R2 점수: {:.4f}".format(ann_r2)


# ============================================================
# [프로그램 3] 간단한 계산기 (보너스)
# ============================================================
def calculator(expression):
    if not re.fullmatch(r"[0-9+\-*/().%\s]+", expression):
        return "계산할 수 없는 식입니다."
    try:
        return "{} = {}".format(expression, eval(expression, {'__builtins__': {}}))
    except Exception as e:
        return "계산 오류: {}".format(e)


# ============================================================
# 프로그램 등록부: LLM이 이 목록을 보고 어떤 프로그램을 쓸지 고른다
# ============================================================
TOOLS = {
    "fuel_predict": {
        "func": fuel_predict,
        "desc": "선박 속도로 주기관 연료소비량을 예측한다. args: {\"speed\": 14}",
    },
    "fuel_compare": {
        "func": fuel_compare,
        "desc": "선형회귀와 비선형회귀의 성능을 비교한다. args: {}",
    },
    "ann_predict": {
        "func": ann_predict,
        "desc": "요트 선체저항을 예측한다. args: {\"froude\": 0.35}",
    },
    "ann_accuracy": {
        "func": ann_accuracy,
        "desc": "ANN 모델의 정확도(R2)를 알려준다. args: {}",
    },
    "calculator": {
        "func": calculator,
        "desc": "수식을 계산한다. args: {\"expression\": \"3*(4+5)\"}",
    },
}


# ============================================================
# LLM 부분
# ============================================================
def build_system_prompt():
    tool_text = "\n".join(
        "- {}: {}".format(name, t["desc"]) for name, t in TOOLS.items()
    )
    return (
        "너는 사용자의 프로그램들을 대신 실행해 주는 한국어 비서야.\n"
        "사용할 수 있는 프로그램:\n"
        + tool_text
        + "\n\n규칙:\n"
        "1. 사용자가 위 프로그램의 기능을 원하면 설명 없이 JSON만 출력해.\n"
        '   형식: {"tool": "프로그램이름", "args": {...}}\n'
        "2. 프로그램이 필요 없는 일반 대화면 JSON 없이 자연스럽게 한국어로 답해."
    )


def ask_llm(messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()


def try_run_tool(reply):
    """LLM 답변에 JSON이 있으면 해당 프로그램을 실행해서 결과를 반환, 없으면 None"""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        call = json.loads(match.group())
        tool = TOOLS[call["tool"]]
        return tool["func"](**call.get("args", {}))
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def main():
    print("대화로 프로그램을 실행해 보세요. (종료: quit)")
    print("예) '선박 속도 14노트일 때 연료소비량 예측해줘' / '선형이랑 비선형 성능 비교해줘'")
    print("    '프루드수 0.35일 때 선체저항 예측해줘' / 'ANN 정확도 알려줘' / '12*7 계산해줘'\n")

    messages = [{"role": "system", "content": build_system_prompt()}]

    while True:
        user_input = input("나: ").strip()
        if user_input.lower() in ("quit", "exit", "종료"):
            print("종료합니다.")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        reply = ask_llm(messages)

        result = try_run_tool(reply)
        if result is not None:
            print("[프로그램 실행] {}\n".format(result))
            messages.append({"role": "assistant", "content": result})
        else:
            print("AI: {}\n".format(reply))
            messages.append({"role": "assistant", "content": reply})


# ============================================================
# 프로그램 시작: 모델/데이터 준비 (처음 한 번만 실행됨)
# ============================================================
if __name__ == "__main__":
    print("회귀 모델과 ANN을 학습하는 중입니다...")
    linear_model, poly_model, fuel_scores = train_fuel_models()
    ann_model, ann_scaler, ann_r2, feature_mean = train_ann()

    print("LLM을 불러오는 중입니다... (처음엔 다운로드로 오래 걸릴 수 있어요)")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    main()