import { useState } from "react";
import { CheckCircle2, Loader2, Search, UserPlus, Users, X } from "lucide-react";
import { useCreatePatient, usePatients } from "../../hooks/useApi";
import { cn } from "../../lib/utils";
import type { Patient } from "../../api/types";

interface PatientSelectorProps {
  selectedPatient: Patient | null;
  onSelect: (patient: Patient) => void;
}

export function PatientSelector({ selectedPatient, onSelect }: PatientSelectorProps) {
  const [search, setSearch] = useState("");
  const [showCreate, setShowCreate] = useState(false);

  const [name, setName] = useState("");
  const [patientCode, setPatientCode] = useState("");
  const [gender, setGender] = useState<"male" | "female" | "other" | "">("");
  const [dob, setDob] = useState("");
  const [medicalHistory, setMedicalHistory] = useState("");

  const { data, isLoading, isError, error } = usePatients(search);
  const createPatient = useCreatePatient();

  const patients = data?.patients ?? [];

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    try {
      const res = await createPatient.mutateAsync({
        name: name.trim(),
        patient_code: patientCode.trim() || undefined,
        gender: gender || undefined,
        date_of_birth: dob || undefined,
        medical_history: medicalHistory.trim() || undefined,
      });
      onSelect(res.data);
      setName("");
      setPatientCode("");
      setGender("");
      setDob("");
      setMedicalHistory("");
      setShowCreate(false);
    } catch {
      // Displayed via createPatient.error
    }
  };

  return (
    <div className="glass-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Users size={16} className="text-accent-600 dark:text-accent-400" />
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
              Step 1 · Select or Register Patient
            </h3>
            <p className="text-[11px] text-slate-500">
              Every clinical assessment is linked to a pseudonymous patient record.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setShowCreate((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-xl border border-accent-500/30 bg-accent-500/10 px-3.5 py-2 text-xs font-semibold text-accent-700 dark:text-accent-300 hover:bg-accent-500/15 transition-colors"
        >
          {showCreate ? (
            <>
              <X size={14} /> Cancel
            </>
          ) : (
            <>
              <UserPlus size={14} /> New Patient
            </>
          )}
        </button>
      </div>

      {/* Quick create inline form */}
      {showCreate && (
        <form
          onSubmit={handleCreate}
          className="rounded-xl border border-accent-500/25 bg-accent-50/40 dark:bg-accent-500/5 p-4 space-y-3"
        >
          <p className="text-xs font-bold text-slate-800 dark:text-slate-200">
            Register Patient (Use Synthetic / De-identified Details Only)
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="patient-name" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Patient Name / Alias *
              </label>
              <input
                id="patient-name"
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g., Case Subject A"
                className="clinical-input"
              />
            </div>

            <div>
              <label htmlFor="patient-code" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Patient Code (Optional — auto-generated)
              </label>
              <input
                id="patient-code"
                type="text"
                value={patientCode}
                onChange={(e) => setPatientCode(e.target.value)}
                placeholder="e.g., PAT-DEMO-01"
                className="clinical-input"
              />
            </div>

            <div>
              <label htmlFor="patient-gender" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Sex / Gender
              </label>
              <select
                id="patient-gender"
                value={gender}
                onChange={(e) => setGender(e.target.value as "male" | "female" | "other" | "")}
                className="clinical-input"
              >
                <option value="">Unspecified</option>
                <option value="male">Male</option>
                <option value="female">Female</option>
                <option value="other">Other</option>
              </select>
            </div>

            <div>
              <label htmlFor="patient-dob" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
                Date of Birth
              </label>
              <input
                id="patient-dob"
                type="date"
                value={dob}
                onChange={(e) => setDob(e.target.value)}
                className="clinical-input"
              />
            </div>
          </div>

          <div>
            <label htmlFor="patient-history" className="block text-[11px] font-semibold text-slate-600 dark:text-slate-400 mb-1">
              Brief Medical History (Optional)
            </label>
            <input
              id="patient-history"
              type="text"
              value={medicalHistory}
              onChange={(e) => setMedicalHistory(e.target.value)}
              placeholder="e.g., Hypertension, routine stress ECG screening"
              className="clinical-input"
            />
          </div>

          {createPatient.isError && (
            <p className="text-xs text-red-600 dark:text-red-400">
              {createPatient.error.message}
            </p>
          )}

          <button
            type="submit"
            disabled={!name.trim() || createPatient.isPending}
            className="inline-flex items-center gap-2 rounded-xl bg-accent-600 hover:bg-accent-700 disabled:bg-slate-300 dark:disabled:bg-slate-800 px-4 py-2 text-xs font-bold text-white transition-colors"
          >
            {createPatient.isPending ? (
              <>
                <Loader2 size={14} className="animate-spin" /> Creating...
              </>
            ) : (
              <>
                <UserPlus size={14} /> Save & Select Patient
              </>
            )}
          </button>
        </form>
      )}

      {/* Search & Select */}
      <div className="relative">
        <Search size={15} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400" />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search patients by name or PAT-code..."
          aria-label="Search patients"
          className="clinical-input pl-10"
        />
      </div>

      {isLoading ? (
        <p className="text-xs text-slate-500">Loading patients...</p>
      ) : isError ? (
        <p className="text-xs text-red-500">{error.message}</p>
      ) : patients.length === 0 ? (
        <p className="text-xs text-slate-500 py-2">
          No patient records found yet. Click <strong>New Patient</strong> above to register a synthetic/demo patient.
        </p>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 max-h-48 overflow-y-auto pr-1">
          {patients.map((p) => {
            const isSelected = selectedPatient?.patient_id === p.patient_id;
            return (
              <button
                key={p.patient_id}
                type="button"
                onClick={() => onSelect(p)}
                className={cn(
                  "flex items-center justify-between gap-2 rounded-xl border px-3.5 py-2.5 text-left transition-all",
                  isSelected
                    ? "border-accent-500 bg-accent-500/10 text-slate-900 dark:text-white"
                    : "border-slate-200 dark:border-slate-700/50 bg-white/70 dark:bg-slate-900/40 text-slate-700 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-600"
                )}
              >
                <div className="min-w-0">
                  <p className="text-xs font-bold truncate">{p.name}</p>
                  <p className="text-[10px] font-mono text-slate-500 truncate">
                    {p.patient_code}
                    {p.gender ? ` · ${p.gender}` : ""}
                  </p>
                </div>
                {isSelected && (
                  <CheckCircle2 size={15} className="text-accent-600 dark:text-accent-400 shrink-0" />
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
