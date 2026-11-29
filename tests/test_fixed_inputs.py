import asyncio

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel, ConfigDict, Field
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from predikit import ModelTool


class FullIrisInput(BaseModel):
    sepal_length: float = Field(description="Sepal length in cm", ge=0.0)
    sepal_width: float = Field(description="Sepal width in cm", ge=0.0)
    petal_length: float = Field(description="Petal length in cm", ge=0.0)
    petal_width: float = Field(description="Petal width in cm", ge=0.0)


class PartialIrisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    petal_length: float = Field(description="Petal length in cm", ge=0.0)
    petal_width: float = Field(description="Petal width in cm", ge=0.0)


@pytest.fixture
def df_model():
    X, y = load_iris(return_X_y=True)
    df_X = pd.DataFrame(
        X,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    clf = LogisticRegression(max_iter=200).fit(df_X, y)
    return clf


def test_fixed_inputs_with_full_schema(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    assert tool.fixed_inputs == {"sepal_length": 5.1, "sepal_width": 3.5}
    assert tool.context_injections == {"sepal_length": 5.1, "sepal_width": 3.5}

    # Only supply petal measurements; fixed inputs injected automatically
    result = tool.invoke({"petal_length": 1.4, "petal_width": 0.2})
    assert "species" in result
    assert result["species"] in [0, 1, 2]


def test_context_injections_alias(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        context_injections={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    assert tool.fixed_inputs == {"sepal_length": 5.1, "sepal_width": 3.5}
    result = tool.invoke({"petal_length": 1.4, "petal_width": 0.2})
    assert "species" in result


def test_caller_can_override_fixed_inputs(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    # Caller explicitly overrides sepal_length
    result = tool.invoke(
        {
            "sepal_length": 6.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        }
    )
    assert "species" in result


def test_fixed_inputs_with_partial_schema(df_model):
    tool = ModelTool(
        model=df_model,
        name="partial_iris_predictor",
        description="Predict iris species with partial input schema",
        input_schema=PartialIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    # Partial schema only expects petal_length and petal_width
    result = tool.invoke({"petal_length": 1.4, "petal_width": 0.2})
    assert "species" in result
    assert result["species"] in [0, 1, 2]


def test_invalid_fixed_inputs_type(df_model):
    with pytest.raises(TypeError, match="fixed_inputs must be a dictionary"):
        ModelTool(
            model=df_model,
            name="bad_tool",
            description="",
            input_schema=FullIrisInput,
            output_name="species",
            output_description="",
            fixed_inputs="not_a_dict",  # type: ignore
        )

    with pytest.raises(TypeError, match="context_injections must be a dictionary"):
        ModelTool(
            model=df_model,
            name="bad_tool",
            description="",
            input_schema=FullIrisInput,
            output_name="species",
            output_description="",
            context_injections=["not", "a", "dict"],  # type: ignore
        )


def test_missing_model_features_raise(df_model):
    class IncompleteInput(BaseModel):
        petal_length: float

    # Only provides petal_length in schema and sepal_length in fixed_inputs;
    # sepal_width and petal_width are missing!
    with pytest.raises(ValueError, match="missing model features"):
        ModelTool(
            model=df_model,
            name="incomplete_tool",
            description="",
            input_schema=IncompleteInput,
            output_name="species",
            output_description="",
            fixed_inputs={"sepal_length": 5.1},
        )


def test_unknown_fixed_inputs_raise(df_model):
    with pytest.raises(ValueError, match="unknown feature"):
        ModelTool(
            model=df_model,
            name="typo_tool",
            description="",
            input_schema=PartialIrisInput,
            output_name="species",
            output_description="",
            fixed_inputs={"sepal_len_typo": 5.1, "sepal_width": 3.5},
        )


def test_unnamed_model_fixed_inputs_width():
    X = np.array([[1.0, 0.0, 10.0], [2.0, 1.0, 20.0], [3.0, 0.0, 30.0]])
    y = np.array([0, 1, 0])
    clf = LogisticRegression().fit(X, y)

    class TwoFeatureInput(BaseModel):
        first: float
        second: float

    # 2 fields in schema + 1 in fixed_inputs == 3 features expected by model -> succeeds
    tool = ModelTool(
        model=clf,
        name="unnamed_partial",
        description="",
        input_schema=TwoFeatureInput,
        output_name="result",
        output_description="",
        fixed_inputs={"third": 10.0},
    )
    res = tool.invoke({"first": 1.5, "second": 0.5})
    assert "result" in res

    # Wrong total width fails
    with pytest.raises(ValueError, match="define 4 fields, but the model expects 3 features"):
        ModelTool(
            model=clf,
            name="unnamed_wrong",
            description="",
            input_schema=TwoFeatureInput,
            output_name="result",
            output_description="",
            fixed_inputs={"third": 10.0, "fourth": 20.0},
        )


def test_to_openai_removes_fixed_inputs_from_required(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    schema = tool.to_openai()
    params = schema["function"]["parameters"]
    assert set(params["required"]) == {"petal_length", "petal_width"}
    assert "sepal_length" not in params["required"]
    assert "sepal_width" not in params["required"]


def test_to_openai_all_inputs_fixed(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )

    schema = tool.to_openai()
    params = schema["function"]["parameters"]
    assert "required" not in params


def test_to_openai_partial_schema(df_model):
    tool = ModelTool(
        model=df_model,
        name="partial_iris_predictor",
        description="Predict iris species",
        input_schema=PartialIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    schema = tool.to_openai()
    params = schema["function"]["parameters"]
    assert set(params["properties"].keys()) == {"petal_length", "petal_width"}
    assert set(params["required"]) == {"petal_length", "petal_width"}


def test_to_langchain_with_fixed_inputs(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    lc_tool = tool.to_langchain()
    res = lc_tool.invoke({"petal_length": 1.4, "petal_width": 0.2})
    assert "species" in res


def test_to_callable_with_fixed_inputs(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    fn = tool.to_callable()
    res = fn(petal_length=1.4, petal_width=0.2)
    assert "species" in res


def test_invoke_many_with_fixed_inputs(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    batch = [
        {"petal_length": 1.4, "petal_width": 0.2},
        {"petal_length": 4.5, "petal_width": 1.5},
    ]
    results = tool.invoke_many(batch)
    assert len(results) == 2
    assert "species" in results[0]
    assert "species" in results[1]


def test_ainvoke_with_fixed_inputs(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    res = asyncio.run(tool.ainvoke({"petal_length": 1.4, "petal_width": 0.2}))
    assert "species" in res


def test_validation_error_on_invalid_input(df_model):
    tool = ModelTool(
        model=df_model,
        name="iris_predictor",
        description="Predict iris species",
        input_schema=FullIrisInput,
        output_name="species",
        output_description="Iris species class",
        fixed_inputs={"sepal_length": 5.1, "sepal_width": 3.5},
    )

    # petal_length ge=0 constraint violation
    with pytest.raises(ValueError, match="Input validation failed"):
        tool.invoke({"petal_length": -1.0, "petal_width": 0.2})
