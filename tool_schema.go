package react

import (
	"encoding/json"
	"reflect"
	"strconv"
	"strings"
	"time"
)

// canonicalizeJSON returns a compact, deterministically key-ordered copy of raw
// JSON so tool schemas serialize identically across providers and runs regardless
// of how raw JSON was originally formatted. Invalid or empty input is returned
// as a copied slice untouched so callers can still run validation on it.
func canonicalizeJSON(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return nil
	}
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return append(json.RawMessage(nil), raw...)
	}
	b, err := json.Marshal(v)
	if err != nil {
		return append(json.RawMessage(nil), raw...)
	}
	return json.RawMessage(b)
}

// SchemaFor returns the JSON Schema for T.
//
// Supported struct tags:
//
//	json:"name,omitempty"  property name; omitempty or a pointer type makes it optional
//	desc:"..."             property description
//	enum:"a,b,c"           allowed values
//	required:"true|false"  override the inferred required-ness
func SchemaFor[T any]() json.RawMessage {
	return Schema(reflect.TypeFor[T]())
}

// Schema returns the JSON Schema for t.
func Schema(t reflect.Type) json.RawMessage {
	if t == nil {
		return json.RawMessage("{}")
	}
	s := schemaOf(t, map[reflect.Type]bool{})
	if s["type"] == nil && t.Kind() != reflect.Interface {
		s["type"] = "object"
	}
	b, err := json.Marshal(s)
	if err != nil {
		panic(err) // only plain maps/strings are marshalled; cannot fail
	}
	return b
}

var (
	timeType = reflect.TypeFor[time.Time]()
	rawType  = reflect.TypeFor[json.RawMessage]()
)

func schemaOf(t reflect.Type, visiting map[reflect.Type]bool) map[string]any {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	switch t {
	case timeType:
		return map[string]any{"type": "string", "format": "date-time"}
	case rawType:
		return map[string]any{}
	}
	switch t.Kind() {
	case reflect.String:
		return map[string]any{"type": "string"}
	case reflect.Bool:
		return map[string]any{"type": "boolean"}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return map[string]any{"type": "integer"}
	case reflect.Float32, reflect.Float64:
		return map[string]any{"type": "number"}
	case reflect.Slice, reflect.Array:
		if t.Kind() == reflect.Slice && t.Elem().Kind() == reflect.Uint8 {
			return map[string]any{"type": "string", "contentEncoding": "base64"}
		}
		if visiting[t] {
			return map[string]any{"type": "array"} // recursive type: stop
		}
		visiting[t] = true
		defer delete(visiting, t)
		return map[string]any{"type": "array", "items": schemaOf(t.Elem(), visiting)}
	case reflect.Map:
		if visiting[t] {
			return map[string]any{"type": "object"} // recursive type: stop
		}
		visiting[t] = true
		defer delete(visiting, t)
		return map[string]any{"type": "object", "additionalProperties": schemaOf(t.Elem(), visiting)}
	case reflect.Struct:
		if visiting[t] {
			return map[string]any{"type": "object"} // recursive type: stop
		}
		visiting[t] = true
		defer delete(visiting, t)
		props := map[string]any{}
		reqSet := map[string]bool{}
		var required []string
		addStructFields(t, visiting, props, reqSet, &required, false)
		s := map[string]any{"type": "object", "properties": props}
		if len(required) > 0 {
			s["required"] = required
		}
		return s
	default: // interface, any, etc.
		return map[string]any{}
	}
}

func addStructFields(t reflect.Type, visiting map[reflect.Type]bool, props map[string]any, reqSet map[string]bool, required *[]string, forceOptional bool) {
	type embedded struct {
		ft       reflect.Type
		optional bool
	}
	var embeddeds []embedded

	// Pass 1: direct fields take precedence over fields promoted from embedded structs.
	for i := range t.NumField() {
		f := t.Field(i)
		tag := f.Tag.Get("json")
		if tag == "-" {
			continue
		}
		name, opts, _ := strings.Cut(tag, ",")
		if f.Anonymous && name == "" {
			ft := f.Type
			isPtr := ft.Kind() == reflect.Pointer
			for ft.Kind() == reflect.Pointer {
				ft = ft.Elem()
			}
			if ft.Kind() == reflect.Struct {
				embeddeds = append(embeddeds, embedded{
					ft:       ft,
					optional: forceOptional || isPtr || strings.Contains(opts, "omitempty"),
				})
				continue
			}
		}
		if !f.IsExported() {
			continue
		}
		if name == "" {
			name = f.Name
		}
		if _, exists := props[name]; exists {
			continue
		}
		ps := schemaOf(f.Type, visiting)
		if d := f.Tag.Get("desc"); d != "" {
			ps["description"] = d
		}
		if e := f.Tag.Get("enum"); e != "" {
			ps["enum"] = enumValues(e, ps["type"])
		}
		props[name] = ps

		req := !forceOptional && f.Type.Kind() != reflect.Pointer && !strings.Contains(opts, "omitempty")
		switch f.Tag.Get("required") {
		case "true":
			req = true
		case "false":
			req = false
		}
		if req && !reqSet[name] {
			reqSet[name] = true
			*required = append(*required, name)
		}
	}

	// Pass 2: promoted fields from embedded structs.
	for _, em := range embeddeds {
		if visiting[em.ft] {
			continue
		}
		visiting[em.ft] = true
		addStructFields(em.ft, visiting, props, reqSet, required, em.optional)
		delete(visiting, em.ft)
	}
}

func enumValues(spec string, typ any) []any {
	var out []any
	for _, v := range strings.Split(spec, ",") {
		v = strings.TrimSpace(v)
		switch typ {
		case "integer":
			if n, err := strconv.ParseInt(v, 10, 64); err == nil {
				out = append(out, n)
				continue
			}
		case "number":
			if n, err := strconv.ParseFloat(v, 64); err == nil {
				out = append(out, n)
				continue
			}
		case "boolean":
			if b, err := strconv.ParseBool(v); err == nil {
				out = append(out, b)
				continue
			}
		}
		out = append(out, v)
	}
	return out
}
