import { useMemo } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Loader2, RotateCcw, Send, Upload } from "lucide-react";
import type { SchemaProperty, SpecialtySchema } from "../../api/types";

interface SchemaFormProps {
  schema: SpecialtySchema;
  onSubmit: (data: Record<string, unknown>) => void;
  isLoading: boolean;
  disabled?: boolean;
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
}: SchemaFormProps) {
  const properties = schema.properties ?? {};
  const zodSchema = useMemo(() => buildDynamicZodSchema(schema), [schema]);
  const groups = useMemo(() => getGroupedFields(properties), [properties]);

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<Record<string, unknown>>({
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    resolver: zodResolver(zodSchema) as any,
  });

  const handleFormSubmit = (values: Record<string, unknown>) => {
    if (isLoading || disabled) return;
    onSubmit(values);
  };

  return (
    <form onSubmit={handleSubmit(handleFormSubmit)} noValidate className="space-y-6">
      {groups.map((group) => (
        <div
          key={group.name}
          className="rounded-xl border border-slate-200 dark:border-slate-700/40 bg-slate-50/50 dark:bg-slate-900/30 p-5"
        >
          <h3 className="text-[11px] font-bold uppercase tracking-[0.16em] text-accent-600 dark:text-accent-400 mb-4">
            {group.name}
          </h3>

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

              return (
                <div key={key} className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <label
                      htmlFor={`field-${key}`}
                      className="block text-xs font-semibold text-slate-700 dark:text-slate-300"
                    >
                      {label}
                      {unit && (
                        <span className="ml-1.5 font-normal text-slate-500">({unit})</span>
                      )}
                    </label>
                    {prop.minimum !== undefined && prop.maximum !== undefined && (
                      <span className="text-[10px] font-mono text-slate-400 dark:text-slate-500">
                        {prop.minimum}–{prop.maximum}
                      </span>
                    )}
                  </div>

                  {isFile ? (
                    <label
                      htmlFor={`field-${key}`}
                      className="flex items-center justify-center gap-2 rounded-xl border border-dashed border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900/50 px-4 py-4 text-xs text-slate-500 cursor-pointer hover:border-accent-500/50"
                    >
                      <Upload size={15} />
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
                      {...register(key)}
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
                      placeholder={prop.description ?? `Enter ${label}`}
                      {...register(key)}
                      className="clinical-input"
                    />
                  ) : (
                    <input
                      id={`field-${key}`}
                      type="text"
                      placeholder={prop.description ?? `Enter ${label}`}
                      {...register(key)}
                      className="clinical-input"
                    />
                  )}

                  {prop.description && !fieldError && (
                    <p className="text-[11px] text-slate-500 leading-snug">{prop.description}</p>
                  )}

                  {fieldError && (
                    <p role="alert" className="text-[11px] font-medium text-red-600 dark:text-red-400">
                      {fieldError}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ))}

      <div className="flex flex-wrap items-center gap-3 pt-1">
        <button
          type="submit"
          disabled={isLoading || disabled}
          className="inline-flex flex-1 sm:flex-none items-center justify-center gap-2 rounded-xl bg-accent-600 hover:bg-accent-700 disabled:bg-slate-200 dark:disabled:bg-slate-800 disabled:text-slate-400 dark:disabled:text-slate-600 px-6 py-3 text-sm font-bold text-white transition-all shadow-sm hover:shadow-glow"
        >
          {isLoading ? (
            <>
              <Loader2 size={16} className="animate-spin" />
              Running Assessment...
            </>
          ) : (
            <>
              <Send size={16} />
              Run AI Assessment
            </>
          )}
        </button>

        <button
          type="button"
          onClick={() => reset()}
          disabled={isLoading}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-700/60 bg-white dark:bg-slate-800/40 px-4 py-3 text-xs font-semibold text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
        >
          <RotateCcw size={14} />
          Clear Form
        </button>
      </div>
    </form>
  );
}
