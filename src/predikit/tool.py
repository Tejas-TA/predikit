from __future__ import annotations

import asyncio
import copy
import logging
import time
import warnings
from collections.abc import Callable, Sequence
from types import UnionType
from typing import Any, Union, cast, get_args, get_origin

import numpy as np
from pydantic import BaseModel, ValidationError, create_model

from .coerce import coerce_inputs, coerce_value
from .exceptions import LowConfidenceError
from .exporters.langchain import to_langchain_tool
from .exporters.openai import to_openai_schema
from .introspect import introspect

_VALID_ON_LOW_CONFIDENCE = {"warn", "raise", "fallback"}
_SCALAR_TYPES = (bool, int, float, str)
_NONE_TYPE = type(None)
logger = logging.getLogger(__name__)


class ModelTool:
    """Wraps a fitted sklearn-compatible model as an LLM-callable tool."""

    def __init__(
        self,
        model: Any,
        name: str,
        description: str,
        input_schema: type[BaseModel],
        output_name: str,
        output_description: str,
        confidence_threshold: float | None = None,
        on_low_confidence: str = "warn",
        fallback_tool: ModelTool | None = None,
        verbose: bool = False,
        fixed_inputs: dict[str, Any] | None = None,
        context_injections: dict[str, Any] | None = None,
    ) -> None:
        if confidence_threshold is not None and not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold!r}"
            )
        if on_low_confidence not in _VALID_ON_LOW_CONFIDENCE:
            raise ValueError(
                f"on_low_confidence must be one of {_VALID_ON_LOW_CONFIDENCE}, got {on_low_confidence!r}"
            )
        if on_low_confidence == "fallback" and fallback_tool is None:
            raise ValueError(
                "on_low_confidence='fallback' requires a fallback_tool to be provided."
            )
        if fixed_inputs is not None and not isinstance(fixed_inputs, dict):
            raise TypeError(f"fixed_inputs must be a dictionary, got {type(fixed_inputs).__name__}")
        if context_injections is not None and not isinstance(context_injections, dict):
            raise TypeError(
                f"context_injections must be a dictionary, got {type(context_injections).__name__}"
            )

        injections: dict[str, Any] = {}
        if context_injections:
            injections.update(context_injections)
        if fixed_inputs:
            injections.update(fixed_inputs)
        self.fixed_inputs = injections
        self.context_injections = injections

        self.model = model
        self.name = name
        self.description = description

        fixed_in_schema = {
            k: v for k, v in self.fixed_inputs.items() if k in input_schema.model_fields
        }
        if fixed_in_schema:
            field_definitions: dict[str, Any] = {}
            for name in fixed_in_schema:
                field = input_schema.model_fields[name]
                field_copy = copy.deepcopy(field)
                field_copy.default = fixed_in_schema[name]
                field_copy.default_factory = None
                annotation = field.annotation if field.annotation is not None else Any
                field_definitions[name] = (annotation, field_copy)
            self.input_schema = cast(
                type[BaseModel],
                create_model(
                    input_schema.__name__,
                    __base__=input_schema,
                    **field_definitions,
                ),
            )
        else:
            self.input_schema = input_schema

        self.output_name = output_name
        self.output_description = output_description
        self._meta = introspect(model)
        self._validate_schema_compatibility()
        self.confidence_threshold = confidence_threshold
        if confidence_threshold is not None and self._meta.get("task") != "classification":
            warnings.warn(
                f"confidence_threshold is set on '{name}' but the model is a regressor; "
                "the threshold will have no effect.",
                UserWarning,
                stacklevel=2,
            )
        elif (
            confidence_threshold is not None
            and self._meta.get("task") == "classification"
            and not hasattr(model, "predict_proba")
        ):
            warnings.warn(
                f"confidence_threshold is set on '{name}' but the model has no predict_proba "
                "method; the threshold will have no effect.",
                UserWarning,
                stacklevel=2,
            )
        self.on_low_confidence = on_low_confidence
        self.fallback_tool = fallback_tool
        self.verbose = verbose

    def _validate_schema_compatibility(self) -> None:
        """Fail early when a model and input schema / fixed_inputs have incompatible features."""
        feature_names = self._meta.get("feature_names")
        n_features = self._meta.get("n_features")
        if feature_names is not None:
            valid_keys = set(feature_names) | set(self.input_schema.model_fields.keys())
            unknown_keys = [k for k in self.fixed_inputs if k not in valid_keys]
            if unknown_keys:
                raise ValueError(
                    f"fixed_inputs contains unknown feature(s) for '{self.name}': {unknown_keys}. "
                    f"Model features: {feature_names}"
                )
            available = set(self.input_schema.model_fields.keys()) | set(self.fixed_inputs.keys())
            missing = [f for f in feature_names if f not in available]
            if missing:
                raise ValueError(
                    f"Input schema and fixed inputs for '{self.name}' are missing model features: {missing}. "
                    f"Field names in your Pydantic schema or fixed_inputs must match the column names "
                    f"used during model training. "
                    f"Available: {sorted(available)}, model expects: {feature_names}"
                )
            return

        if n_features is None:
            return

        schema_features = len(self.input_schema.model_fields)
        fixed_count = len([k for k in self.fixed_inputs if k not in self.input_schema.model_fields])
        total_features = schema_features + fixed_count
        if not self.fixed_inputs:
            if schema_features != n_features:
                raise ValueError(
                    f"Input schema for '{self.name}' defines {schema_features} fields, but the "
                    f"model expects {n_features} features. The model was fitted without named "
                    "features, so the schema fields must match the training feature count."
                )
        else:
            if total_features != n_features:
                raise ValueError(
                    f"Input schema and fixed inputs for '{self.name}' define {total_features} fields, but the "
                    f"model expects {n_features} features. The model was fitted without named "
                    "features, so the schema fields and fixed inputs must match the training feature count."
                )

    def invoke(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Validate inputs, run prediction, return {output_name: value}."""
        if self.verbose:
            logger.info("Invoking tool %s with input %s", self.name, input_dict)

        features = self._validate_input(input_dict)
        X = self._to_array(features)

        start_time = time.perf_counter()
        prediction = self.model.predict(X)[0]
        duration = (time.perf_counter() - start_time) * 1000

        prediction = _native_value(prediction)

        if self.verbose:
            logger.info("Tool %s predicted %s in %.2f ms", self.name, prediction, duration)

        if (
            self.confidence_threshold is not None
            and self._meta["task"] == "classification"
            and hasattr(self.model, "predict_proba")
        ):
            proba = self.model.predict_proba(X)[0]
            confidence = float(max(proba))
            if confidence < self.confidence_threshold:
                return self._handle_low_confidence(input_dict, prediction, confidence)

        return {self.output_name: prediction}

    def invoke_many(self, input_dicts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate and predict a batch of inputs in one estimator call.

        Results preserve input order. Every record is validated before prediction,
        so malformed input never produces a partial batch result.
        """
        if not isinstance(input_dicts, Sequence) or isinstance(input_dicts, (str, bytes)):
            raise TypeError("input_dicts must be a sequence of dictionaries.")
        if not input_dicts:
            return []

        feature_rows = [
            self._validate_input(item, index=index) for index, item in enumerate(input_dicts)
        ]
        X = self._to_array_many(feature_rows)
        start_time = time.perf_counter()
        predictions = self.model.predict(X)
        duration = (time.perf_counter() - start_time) * 1000
        if len(predictions) != len(input_dicts):
            raise ValueError(
                f"Model for '{self.name}' returned {len(predictions)} predictions for "
                f"{len(input_dicts)} inputs."
            )
        results = [{self.output_name: _native_value(value)} for value in predictions]

        if self.verbose:
            logger.info(
                "Batch tool %s processed %d inputs in %.2f ms",
                self.name,
                len(input_dicts),
                duration,
            )

        if (
            self.confidence_threshold is not None
            and self._meta["task"] == "classification"
            and hasattr(self.model, "predict_proba")
        ):
            probabilities = self.model.predict_proba(X)
            if len(probabilities) != len(input_dicts):
                raise ValueError(
                    f"Model for '{self.name}' returned {len(probabilities)} probability rows for "
                    f"{len(input_dicts)} inputs."
                )
            for index, (input_dict, result, proba) in enumerate(
                zip(input_dicts, results, probabilities, strict=True)
            ):
                confidence = float(max(proba))
                if confidence < self.confidence_threshold:
                    results[index] = self._handle_low_confidence(
                        input_dict, result[self.output_name], confidence
                    )
        return results

    async def ainvoke(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Async version of invoke(); runs the blocking call in a thread pool."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.invoke, input_dict)

    async def ainvoke_many(self, input_dicts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Async version of :meth:`invoke_many`."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.invoke_many, input_dicts)

    def to_openai(self) -> dict:
        """Return an OpenAI function-calling schema dict."""
        return to_openai_schema(self)

    def to_langchain(self) -> Any:
        """Return a LangChain StructuredTool."""
        return to_langchain_tool(self)

    def to_callable(self) -> Callable[..., dict[str, Any]]:
        """Return a plain Python function that calls invoke()."""

        def _fn(**kwargs: Any) -> dict[str, Any]:
            return self.invoke(kwargs)

        _fn.__name__ = self.name
        _fn.__doc__ = self.description
        return _fn

    def _handle_low_confidence(
        self, input_dict: dict[str, Any], prediction: Any, confidence: float
    ) -> dict[str, Any]:
        if self.on_low_confidence == "raise":
            raise LowConfidenceError(
                f"'{self.name}' confidence {confidence:.3f} is below threshold {self.confidence_threshold:.3f}"
            )
        if self.on_low_confidence == "fallback" and self.fallback_tool is not None:
            return self.fallback_tool.invoke(input_dict)
        return {self.output_name: prediction, "_confidence": confidence, "_low_confidence": True}

    def _pre_coerce(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        # Runs coerce_value before Pydantic so LLM strings like "yes"/"no" work for bool fields.
        fields = self.input_schema.model_fields
        result = {}
        for k, v in input_dict.items():
            field = fields.get(k)
            annotation = getattr(field, "annotation", None) if field else None
            scalar_type = _scalar_type(annotation)
            if scalar_type is not None and v is not None:
                try:
                    result[k] = coerce_value(v, scalar_type)
                except (ValueError, TypeError):
                    result[k] = v
            else:
                result[k] = v
        return result

    def _validate_input(self, input_dict: dict[str, Any], index: int | None = None) -> list[Any]:
        if not isinstance(input_dict, dict):
            location = f" at index {index}" if index is not None else ""
            raise TypeError(f"Input for '{self.name}'{location} must be a dictionary.")

        schema_keys = set(self.input_schema.model_fields.keys())
        schema_inputs = {
            k: v for k, v in input_dict.items() if k in schema_keys or k not in self.fixed_inputs
        }
        for k, v in self.fixed_inputs.items():
            if k in schema_keys and k not in schema_inputs:
                schema_inputs[k] = v

        pre_coerced = self._pre_coerce(schema_inputs)
        try:
            validated = self.input_schema(**pre_coerced)
        except ValidationError as exc:
            location = f" at index {index}" if index is not None else ""
            raise ValueError(f"Input validation failed for '{self.name}'{location}: {exc}") from exc

        merged_for_model = dict(self.fixed_inputs)
        for k in self.fixed_inputs:
            if k in input_dict:
                merged_for_model[k] = input_dict[k]
        merged_for_model.update(validated.model_dump())

        return coerce_inputs(
            validated,
            self._meta,
            fixed_inputs=merged_for_model if self.fixed_inputs else None,
        )

    def _to_array(self, features: list[Any]) -> Any:
        feature_names = self._meta.get("feature_names")
        if feature_names:
            try:
                import pandas as pd

                return pd.DataFrame([dict(zip(feature_names, features, strict=True))])
            except ImportError:
                pass
        return np.array([features])

    def _to_array_many(self, feature_rows: list[list[Any]]) -> Any:
        feature_names = self._meta.get("feature_names")
        if feature_names:
            try:
                import pandas as pd

                return pd.DataFrame(feature_rows, columns=feature_names)
            except ImportError:
                pass
        return np.array(feature_rows)


def _scalar_type(annotation: Any) -> type | None:
    if annotation in _SCALAR_TYPES:
        return cast(type, annotation)

    if get_origin(annotation) in (Union, UnionType):
        args = [arg for arg in get_args(annotation) if arg is not _NONE_TYPE]
        if len(args) == 1:
            return _scalar_type(args[0])

    return None


def _native_value(value: Any) -> Any:
    """Convert NumPy scalar results to standard Python values."""
    return value.item() if hasattr(value, "item") else value
