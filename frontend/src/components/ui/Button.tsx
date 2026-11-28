import type { ButtonHTMLAttributes } from 'react'
import { cn } from '@/lib/utils'

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'ghost'
  size?: 'sm' | 'md' | 'icon'
}

export function Button({
  className,
  variant = 'secondary',
  size = 'md',
  type = 'button',
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={cn(
        'inline-flex items-center justify-center gap-2 rounded-lg border text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#3156A5]/30 disabled:pointer-events-none disabled:opacity-50',
        variant === 'primary' && 'border-[#3156A5] bg-[#3156A5] text-white hover:bg-[#294990]',
        variant === 'secondary' && 'border-[#E2E6ED] bg-white text-[#172033] hover:bg-[#F7F8FA]',
        variant === 'ghost' && 'border-transparent bg-transparent text-[#64748B] hover:bg-[#F1F3F6] hover:text-[#172033]',
        size === 'sm' && 'h-8 px-3',
        size === 'md' && 'h-10 px-4',
        size === 'icon' && 'h-9 w-9 p-0',
        className,
      )}
      {...props}
    />
  )
}
