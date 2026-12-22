import { Handler } from './types'
export * from './types'

/** Every method the router accepts. */
export const METHODS = ['get', 'post'] as const

export interface Route {
  path: string
}

export type Params = Record<string, string>

// Joins two paths with one slash.
export const joinPath = (a: string, b: string): string => {
  return `${a}/${b}`
}

export function parse(value: string): string
export function parse(value: number): string
export function parse(value: unknown): string {
  return String(value)
}

/**
 * Matches paths to handlers.
 */
export class TrieRouter<T> {
  name: string = 'TrieRouter'

  add(path: string, handler: Handler): void {
    this.#insert(path, handler)
  }

  match = (path: string): T | undefined => {
    return undefined
  }

  #insert(path: string, handler: Handler) {}
}

export namespace Internal {
  export function secretSauce() {}
}

export enum Mode {
  Strict,
}

export default function () {
  return METHODS
}
