import { useEffect, useMemo } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Loader2, Play, RotateCcw, Upload } from "lucide-react";
import type { SchemaProperty, SpecialtySchema } from "../../api/types";
import type { FieldSource } from "./documentMerge";

export interface SchemaExternalPatch {
  seq: number;
  values: Record<string, unknown>;
}

interface SchemaFormProps {
  schema: SpecialtySchema;
  onSubmit: (data: Record<string, unknown>) => void;
  isLoading: boolean;
  disabled?: boolean;
  externalPatch?: SchemaExternalPatch | null;
  fieldSources?: Record<string, FieldSource>;
  onFieldChange?: (fieldName: string, value: unknown) => void;
  onResetAll?: () => void;
}

function buildDynamicZodSchema(schema: SpecialtySchema) {
  const shape: Record<string, z.ZodTypeAny> = {};
  const requiredSet = new Set(schema.required ?? Object.keys(schema.properties ?? {}));

  for (const [key, prop] of Object.entries(schema.properties ?? {})) {
    const isRequired = requiredSet.has(key);
    const label = prop.title ?? prop["x-display-name"] ?? key;

    if (prop.type === "integer" || prop.type === "number") {
      let numSchema = z.coerce.number({
        error: `${label} must be a valid number`,
      });
      if (prop.type === "integer") {
        numSchema = numSchema.int(`${label} must be a whole number`);
      }
      if (prop.minimum !== undefined) {
        numSchema = numSchema.min(prop.minimum, `Minimum allowed is ${prop.minimum}`);
      }
      if (prop.maximum !== undefined) {
        numSchema = numSchema.max(prop.maximum, `Maximum allowed is ${prop.maximum}`);
      }
      shape[key] = isRequired ? numSchema : numSchema.optional();
    } else if (prop.type === "boolean") {
      const boolSchema = z.boolean();
      shape[key] = isRequired ? boolSchema : boolSchema.optional();
    } else {
      let strSchema = z.string();
      if (isRequired) {
        strSchema = strSchema.min(1, `${label} is required`);
      }
      shape[key] = isRequired ? strSchema : strSchema.optional();
    }
  }

  return z.object(shape);
}

function getGroupedFields(properties: Record<string, SchemaProperty>) {
  const groups: Array<{ name: string; entries: Array<[string, SchemaProperty]> }> = [];
  const indexMap = new Map<string, number>();

  for (const entry of Object.entries(properties)) {
    const groupName = entry[1]["ui:group"] ?? "Clinical Parameters";
    let idx = indexMap.get(groupName);
    if (idx === undefined) {
      idx = groups.length;
      indexMap.set(groupName, idx);
      groups.push({ name: groupName, entries: [] });
    }
    groups[idx].entries.push(entry);
  }

  return groups;
}

export function SchemaForm({
  schema,
  onSubmit,
  isLoading,
  disabled = false,
  externalPatch = null,
  fieldSources,
  onFieldChange,
  onResetAll,
}: SchemaFormProps) {
  const properties = schema.properties ?? {};
  const zodSchema = useMemo(() => buildDynamicZodSchema(schema), [schema]);
  const groups = useMemo(() => getGroupedFields(properties), [properties]);

  const {
    register,
    handleSubmit,
    reset,
    setValue,
    formState: { errors },
  } = useForm<Record<string, unknown>>({
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    resolver: zodResolver(zodSchema) as any,
  });

  useEffect(() => {
    if (!externalPatch) return;
    for (const [fieldName, val] of Object.entries(externalPatch.values)) {
      const nextVal = val === null || val === undefined ? "" : val;
      setValue(fieldName, nextVal, {
        shouldValidate: nextVal !== "",
        shouldDirty: true,
      });
    }
  }, [externalPatch, setValue]);

  const handleFormSubmit = (values: Record<string, unknown>) => {
    if (isLoading || disabled) return;
    onSubmit(values);
  };

  return (
    <form onSubmit={handleSubmit(handleFormSubmit)} noValidate className="space-y-4">
      {groups.map((group) => (
        <div
          key={group.name}
          className="rounded-lg border border-border bg-background p-4 space-y-4"
        >
          <div className="flex items-center justify-between gap-2 pb-2.5 border-b border-border">
            <h3 className="text-xs font-semibold text-foreground">{group.name}</h3>
            <span className="text-[11px] font-mono text-muted-foreground">
              {group.entries.length} parameters
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {group.entries.map(([key, prop]) => {
              const label = prop.title ?? prop["x-display-name"] ?? key;
              const unit = prop["ui:unit"] ?? prop["x-unit"];
              const widget = prop["ui:widget"] ?? prop["x-input-type"];
              const uiOptions = prop["ui:options"];
              const hasSelectOptions =
                widget === "select" ||
                (uiOptions && Object.keys(uiOptions).length > 0) ||
                (prop.enum && prop.enum.length > 0);
              const isFile = widget === "file" || prop.format === "binary";
              const fieldError = errors[key]?.message as string | undefined;
              const fieldSource = fieldSources?.[key];

              const registerOptions = onFieldChange
                ? {
                    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
                      onFieldChange(key, e.target.value),
                  }
                : undefined;

              return (
                <div key={key} className="space-y-1.5">
                  <div className="flex items-baseline justify-between gap-2">
                    <label
                      htmlFor={`field-${key}`}
                      className="text-xs font-medium text-foreground truncate"
                    >
                      {label}
                      {unit && (
                        <span className="ml-1 font-normal text-muted-foreground">({unit})</span>
                      )}
                    </label>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {fieldSource && (
                        <span
                          className={`rounded px-1 py-0.5 text-[9px] font-mono uppercase ${
                            fieldSource === "extracted"
                              ? "border border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                              : fieldSource === "edited"
                              ? "border border-sky-500/40 bg-sky-950/40 text-sky-300"
                              : "border border-border bg-card text-muted-foreground"
                          }`}
                        >
                          {fieldSource}
                        </span>
                      )}
                      {prop.minimum !== undefined && prop.maximum !== undefined && (
                        <span className="shrink-0 whitespace-nowrap text-[10px] font-mono text-muted-foreground tabular-nums">
                          [{prop.minimum}–{prop.maximum}]
                        </span>
                      )}
                    </div>
                  </div>

                  {isFile ? (
                    <label
                      htmlFor={`field-${key}`}
                      className="flex items-center justify-center gap-2 rounded-lg border border-dashed border-border bg-card px-4 py-4 text-xs text-muted-foreground cursor-pointer hover:border-zinc-500 transition-colors"
                    >
                      <Upload size={14} />
                      <span>Upload medical image</span>
                      <input
                        id={`field-${key}`}
                        type="file"
                        className="sr-only"
                        {...register(key)}
                      />
                    </label>
                  ) : hasSelectOptions ? (
                    <select
                      id={`field-${key}`}
                      defaultValue=""
                      {...register(key, registerOptions)}
                      className="clinical-input"
                    >
                      <option value="" disabled>
                        Select {label}...
                      </option>
                      {uiOptions
                        ? Object.entries(uiOptions).map(([optVal, optLabel]) => (
                            <option key={optVal} value={optVal}>
                              {optLabel} ({optVal})
                            </option>
                          ))
                        : prop.enum?.map((v) => (
                            <option key={String(v)} value={String(v)}>
                              {String(v)}
                            </option>
                          ))}
                    </select>
                  ) : prop.type === "integer" || prop.type === "number" ? (
                    <input
                      id={`field-${key}`}
                      type="number"
                      step={prop.type === "integer" ? "1" : "any"}
                      placeholder={unit ? `Value (${unit})` : `Enter ${label}`}
                      {...register(key, registerOptions)}
                      className="clinical-input font-mono tabular-nums"
                    />
                  ) : (
                    <input
                      id={`field-${key}`}
                      type="text"
                      placeholder={`Enter ${label}`}
                      {...register(key, registerOptions)}
                      className="clinical-input"
                    />
                  )}

                  {prop.description && !fieldError && (
                    <p className="text-[11px] text-muted-foreground leading-snug">
                      {prop.description}
                    </p>
                  )}

                  {fieldError && (
                    <p role="alert" className="text-[11px] font-medium text-red-500 dark:text-red-400">
                      {fieldError}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ))}

      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-border">
        <button
          type="button"
          onClick={() => {
            reset();
            onResetAll?.();
          }}
          disabled={isLoading}
          className="btn-secondary"
        >
          <RotateCcw size={13} />
          Clear Form
        </button>

        <button
          type="submit"
          disabled={isLoading || disabled}
          className="btn-primary px-5 py-2.5 text-xs font-semibold"
        >
          {isLoading ? (
            <>
              <Loader2 size={14} className="animate-spin" />
              Running Assessment...
            </>
          ) : (
            <>
              <Play size={13} />
              Run AI Assessment
            </>
          )}
        </button>
      </div>
    </form>
  );
}
