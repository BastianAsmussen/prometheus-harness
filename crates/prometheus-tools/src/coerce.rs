//! Repairing a tool call's arguments against the tool's own schema, once the strict parse has
//! failed.
//!
//! Weaker models send `"limit": "20"` for an integer, `"background": "true"` for a boolean, or
//! an array as a string of JSON. Each costs a round, a tool error and a count against the
//! guardrails, for a call whose meaning is plain. So when the arguments do not parse, they are
//! read against the schema and the representation, never the meaning, is corrected: a string
//! that spells a number becomes the number, and so on. Arguments that parse are never touched,
//! a string where the schema says string stays a string (an id `"00123"` keeps its zeros), and a
//! union that already takes the value keeps it. Whatever is repaired still goes through the
//! tool's own parse and checks, so this loosens what is accepted in form, not in substance.

use serde_json::{Map, Number, Value};

/// `input` repaired against `schema`, or `None` when nothing in it needed repair.
pub fn coerce(input: &Value, schema: &Value) -> Option<Value> {
    let fixed = fix(input, schema);
    (fixed != *input).then_some(fixed)
}

/// The value as `schema` asks for it, as far as its representation can be corrected.
fn fix(value: &Value, schema: &Value) -> Value {
    for key in ["anyOf", "oneOf"] {
        let Some(branches) = schema.get(key).and_then(Value::as_array) else {
            continue;
        };
        // A branch that already takes the value keeps it as it is.
        if branches.iter().any(|branch| accepts(value, branch)) {
            return value.clone();
        }
        for branch in branches {
            let fixed = fix(value, branch);
            if fixed != *value && accepts(&fixed, branch) {
                return fixed;
            }
        }
        return value.clone();
    }
    let types = types_of(schema);
    if types.is_empty() || types.iter().any(|kind| is_a(value, kind)) {
        return descend(value, schema);
    }
    for kind in &types {
        if let Some(converted) = convert(value, kind) {
            return descend(&converted, schema);
        }
    }
    value.clone()
}

/// A property's or an element's own repair, inside an object or an array that is right as such.
fn descend(value: &Value, schema: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
                return value.clone();
            };
            let mut fixed = Map::new();
            for (name, inner) in object {
                let repaired = properties
                    .get(name)
                    .map_or_else(|| inner.clone(), |property| fix(inner, property));
                fixed.insert(name.clone(), repaired);
            }
            Value::Object(fixed)
        }
        Value::Array(items) => match schema.get("items") {
            Some(items_schema) if items_schema.is_object() => {
                Value::Array(items.iter().map(|item| fix(item, items_schema)).collect())
            }
            _ => value.clone(),
        },
        _ => value.clone(),
    }
}

/// The JSON types a schema names: `"type": "integer"` or `"type": ["string", "null"]`.
fn types_of(schema: &Value) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// Whether `value` is of the JSON type `kind`.
fn is_a(value: &Value, kind: &str) -> bool {
    match kind {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => false,
    }
}

/// Whether a union's branch takes `value` as it is: its type matches, or it names none (an
/// `enum` or a `const`, which this does not second-guess).
fn accepts(value: &Value, branch: &Value) -> bool {
    let types = types_of(branch);
    types.is_empty() || types.iter().any(|kind| is_a(value, kind))
}

/// `value` as a `kind`, when it spells one: the repair, and only the repair. A string is never
/// made out of anything else.
fn convert(value: &Value, kind: &str) -> Option<Value> {
    match (kind, value) {
        ("integer", Value::String(text)) => {
            let text = text.trim();
            text.parse::<i64>()
                .map(Value::from)
                .or_else(|_| text.parse::<u64>().map(Value::from))
                .ok()
        }
        // `20.0` is whole, and the tool wants an integer.
        ("integer", Value::Number(number)) => {
            let float = number.as_f64()?;
            let whole = float.fract() == 0.0 && float.abs() < 9.0e15;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "checked whole and within 2^53 just above"
            )]
            whole.then(|| Value::from(float as i64))
        }
        ("number", Value::String(text)) => {
            let float = text.trim().parse::<f64>().ok()?;
            Number::from_f64(float).map(Value::Number)
        }
        ("boolean", Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        },
        ("array", Value::String(text)) if text.trim_start().starts_with('[') => {
            serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_array)
        }
        ("object", Value::String(text)) if text.trim_start().starts_with('{') => {
            serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_object)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
                "ratio": {"type": "number"},
                "background": {"type": "boolean"},
                "paths": {"type": "array", "items": {"type": "integer"}},
                "options": {"type": "object", "properties": {"depth": {"type": "integer"}}},
                "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "name": {"type": ["string", "null"]}
            }
        })
    }

    #[test]
    fn a_string_that_spells_the_type_becomes_it() {
        let input = json!({
            "path": "src/lib.rs",
            "limit": "20",
            "ratio": " 0.5 ",
            "background": "True",
        });
        assert_eq!(
            coerce(&input, &schema()),
            Some(json!({
                "path": "src/lib.rs",
                "limit": 20,
                "ratio": 0.5,
                "background": true,
            }))
        );
    }

    #[test]
    fn a_whole_float_is_an_integer_and_a_fractional_one_is_left_to_fail() {
        assert_eq!(
            coerce(&json!({"limit": 20.0}), &schema()),
            Some(json!({"limit": 20}))
        );
        assert_eq!(coerce(&json!({"limit": 20.5}), &schema()), None);
        assert_eq!(coerce(&json!({"limit": "twenty"}), &schema()), None);
        assert_eq!(coerce(&json!({"background": "yes"}), &schema()), None);
    }

    #[test]
    fn a_stringified_array_or_object_is_parsed_and_its_parts_repaired() {
        let input = json!({
            "paths": "[1, \"2\", 3]",
            "options": "{\"depth\": \"4\"}",
        });
        assert_eq!(
            coerce(&input, &schema()),
            Some(json!({"paths": [1, 2, 3], "options": {"depth": 4}}))
        );
        // A string that is not the JSON it looks like stays as it was.
        assert_eq!(coerce(&json!({"paths": "[1, 2"}), &schema()), None);
        // And a string for a list is never read as a bare word.
        assert_eq!(coerce(&json!({"paths": "src"}), &schema()), None);
    }

    #[test]
    fn a_string_stays_a_string_where_the_schema_says_string_or_allows_one() {
        let input = json!({"path": "00123", "id": "00123", "name": "7"});
        assert_eq!(coerce(&input, &schema()), None, "nothing to repair");
        // A union that takes an integer too keeps the string it was given.
        assert_eq!(coerce(&json!({"id": "7"}), &schema()), None);
        // Where only an integer is taken, the digits become one.
        let integer_only =
            json!({"properties": {"id": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}});
        assert_eq!(
            coerce(&json!({"id": "7"}), &integer_only),
            Some(json!({"id": 7}))
        );
    }

    #[test]
    fn what_is_already_right_or_unknown_is_not_touched() {
        let right = json!({"path": "a", "limit": 3, "background": false, "extra": "5"});
        assert_eq!(coerce(&right, &schema()), None);
        assert_eq!(
            coerce(&json!({"limit": "3"}), &json!({})),
            None,
            "no schema"
        );
    }
}
