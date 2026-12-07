import type { ReactNode } from "react";

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: { value: T; label: ReactNode }[];
  value: T;
  onChange(next: T): void;
  label: string;
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex rounded-full border border-line bg-wash p-0.5">
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          aria-pressed={option.value === value}
          onClick={() => onChange(option.value)}
          className={`h-8 rounded-full px-3.5 text-sm max-sm:h-11 whitespace-nowrap transition-colors ${
            option.value === value ? "bg-raised text-ink shadow-[inset_0_0_0_1px_var(--color-line)]" : "text-muted hover:text-ink"
          }`}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** The arrow of the launch site's white pill buttons. */
export function Arrow({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" className={`size-3.5 shrink-0 ${className}`} fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
      <path d="M3 8h9.5M8.5 4l4 4-4 4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** The pointer reticle of the launch site. */
export function Reticle({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={`shrink-0 ${className}`} fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <circle cx="12" cy="12" r="7" />
      <circle cx="12" cy="12" r="1.75" fill="currentColor" stroke="none" />
      <path d="M12 1.5v4M12 18.5v4M1.5 12h4M18.5 12h4" strokeLinecap="round" />
    </svg>
  );
}

export function PrimaryButton({
  children,
  onClick,
  disabled,
  arrow = false,
}: {
  children: ReactNode;
  onClick(): void;
  disabled?: boolean;
  arrow?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="inline-flex h-9 items-center gap-2 rounded-full bg-ink px-4 text-sm font-semibold whitespace-nowrap text-paper transition-[background-color,transform] hover:bg-white active:scale-[0.98] disabled:opacity-40 disabled:active:scale-100 max-sm:h-11"
    >
      {children}
      {arrow ? <Arrow /> : null}
    </button>
  );
}

export function GhostButton({
  children,
  onClick,
  disabled,
}: {
  children: ReactNode;
  onClick(): void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="h-9 max-sm:h-11 rounded-full border border-line bg-transparent px-4 text-sm font-medium whitespace-nowrap text-ink transition-colors hover:border-muted hover:bg-wash disabled:opacity-40"
    >
      {children}
    </button>
  );
}
