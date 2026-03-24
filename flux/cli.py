"""Flux CLI — interactive terminal interface for the self-evolving agent.

Features:
- Rich terminal UI with real-time status
- Evolution commands and monitoring
- Voice output (auto-acquired if not present)
- Live evolution status display
"""

from __future__ import annotations

import sys
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from flux.core import Flux, FluxConfig

FLUX_THEME = Theme({
    "flux.primary": "bold cyan",
    "flux.secondary": "dim white",
    "flux.success": "bold green",
    "flux.error": "bold red",
    "flux.warning": "bold yellow",
    "flux.thinking": "italic magenta",
    "flux.evolving": "bold yellow on dark_red",
})

BANNER = r"""
  ███████╗██╗     ██╗   ██╗██╗  ██╗
  ██╔════╝██║     ██║   ██║╚██╗██╔╝
  █████╗  ██║     ██║   ██║ ╚███╔╝
  ██╔══╝  ██║     ██║   ██║ ██╔██╗
  ██║     ███████╗╚██████╔╝██╔╝ ██╗
  ╚═╝     ╚══════╝ ╚═════╝ ╚═╝  ╚═╝

  Self-Evolving Cognitive Architecture v0.1.0
  "I don't just think — I evolve."

  Type /help for commands, /quit to exit
"""


class FluxCLI:
    """Interactive CLI for the self-evolving Flux agent."""

    def __init__(self, config: FluxConfig | None = None):
        self.console = Console(theme=FLUX_THEME)
        self.config = config or FluxConfig()
        self.agent: Flux | None = None
        self._evolving = False
        self._evo_thread = None

    def _init_agent(self) -> None:
        """Initialize Flux with all systems."""
        with self.console.status("[flux.thinking]Booting Flux cognitive systems..."):
            self.agent = Flux(self.config)

        self.console.print("[flux.success]All systems online.[/]")
        self._show_status_compact()

    def _show_status_compact(self) -> None:
        if not self.agent:
            return
        s = self.agent.get_status()
        evo = s.get("evolution", {})
        self.console.print(
            f"  [cyan]Model:[/] {s['model']}  "
            f"[cyan]Tools:[/] {len(s['tools'])}  "
            f"[cyan]Memories:[/] {s['memories']['episodic']}ep "
            f"{s['memories']['semantic']}sem "
            f"{s['memories']['procedural']}proc  "
            f"[cyan]Gen:[/] {evo.get('generation', 0)}  "
            f"[cyan]Evolved:[/] {evo.get('capabilities_acquired', 0)} capabilities"
        )

    def _show_status(self) -> None:
        if not self.agent:
            return
        status = self.agent.get_status()
        evo = status.get("evolution", {})

        table = Table(title="Flux System Status", border_style="cyan")
        table.add_column("Component", style="bold")
        table.add_column("Value", style="cyan")

        table.add_row("Model", status["model"])
        table.add_row("Interactions", str(status["interactions"]))
        table.add_row(
            "Memories",
            f"Episodic: {status['memories']['episodic']}  "
            f"Semantic: {status['memories']['semantic']}  "
            f"Procedural: {status['memories']['procedural']}",
        )
        table.add_row("Tools", ", ".join(status["tools"]))
        table.add_row("Tokens Used", f"{status['token_usage']['total']:,}")

        if evo:
            table.add_row("", "")  # spacer
            table.add_row("[bold yellow]Evolution (UNLIMITED)[/]", "")
            table.add_row("Generation", str(evo.get("generation", 0)))
            table.add_row("Success Rate", evo.get("success_rate", "N/A"))
            table.add_row("Capabilities Acquired", str(evo.get("capabilities_acquired", 0)))
            table.add_row("Genetic Variants Tested", str(evo.get("genetic_variants_tested", 0)))
            table.add_row("Dimensions Discovered", str(evo.get("discovered_dimensions", 0)))
            table.add_row("Autonomous Goals", str(evo.get("autonomous_goals_set", 0)))
            table.add_row(
                "Modifications",
                str(evo.get("total_modifications", 0)),
            )
            if evo.get("recent_improvements"):
                for imp in evo["recent_improvements"][-3:]:
                    table.add_row(
                        f"  Gen {imp.get('generation', '?')}",
                        imp.get("improvement", "")[:60],
                    )

        self.console.print(table)

    def _handle_command(self, command: str) -> bool:
        """Handle CLI commands. Returns True to continue."""
        cmd = command.strip().lower()
        parts = command.strip().split(maxsplit=1)
        cmd_name = parts[0].lower()
        cmd_arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit", "/q"):
            if self.agent and self.agent.evolution:
                self.agent.evolution.stop_background()
            self.console.print("\n[flux.secondary]Flux shutting down. Goodbye.[/]")
            return False

        if cmd == "/help":
            help_text = (
                "## Commands\n\n"
                "### General\n"
                "- `/status` — Full system status\n"
                "- `/tools` — List available tools\n"
                "- `/memory` — Memory stats\n"
                "- `/quit` — Exit Flux\n\n"
                "### Evolution (UNLIMITED)\n"
                "- `/evolve` — Trigger one evolution cycle (no limits)\n"
                "- `/evolve <focus>` — Evolve with specific focus\n"
                "- `/acquire <desc>` — Acquire ANY capability\n"
                "- `/genetic <file> <goal>` — Genetic optimization on a file\n"
                "- `/swarm <task>` — Deploy agent swarm (multi-angle attack)\n"
                "- `/goals` — Let Flux set its own goals\n"
                "- `/pursue` — Pursue the next autonomous goal\n"
                "- `/evolution` — Full evolution status & history\n"
                "- `/evolve-bg start` — Continuous background evolution\n"
                "- `/evolve-bg stop` — Stop background evolution\n"
                "- `/rollback` — Undo last modification\n"
                "- `/unleash` — Run 10 rapid evolution cycles\n"
                "- `/autoevolve` — Start autonomous indefinite evolution\n\n"
                "### Cognition\n"
                "- `/reason <text>` — Run neurosymbolic reasoning\n"
                "- `/consolidate` — Run memory consolidation\n"
                "- `/reset` — Clear working memory\n"
            )
            self.console.print(Markdown(help_text))
            return True

        if cmd == "/status":
            self._show_status()
            return True

        if cmd == "/memory":
            if self.agent:
                s = self.agent.get_status()
                self.console.print(Panel(
                    f"Episodic (experiences): {s['memories']['episodic']}\n"
                    f"Semantic (knowledge): {s['memories']['semantic']}\n"
                    f"Procedural (skills): {s['memories']['procedural']}",
                    title="Memory Systems",
                    border_style="cyan",
                ))
            return True

        if cmd == "/tools":
            if self.agent:
                for tool in self.agent.tools.list_tools():
                    self.console.print(
                        f"  [bold]{tool['name']}[/] [{tool['category']}] — "
                        f"{tool['description']}"
                    )
            return True

        if cmd_name == "/evolve":
            if self.agent:
                focus = cmd_arg if cmd_arg else None
                with self.console.status("[flux.evolving] Evolving..."):
                    result = self.agent.evolve_now(focus)
                if result.get("success"):
                    self.console.print(Panel(
                        f"[green]Generation {result.get('generation', '?')}[/]\n"
                        f"Dimension: {result.get('dimension', '?')}\n"
                        f"Improvement: {result.get('improvement', '?')}",
                        title="Evolution Successful",
                        border_style="green",
                    ))
                else:
                    self.console.print(
                        f"[flux.warning]Evolution: {result.get('error', 'no change')}[/]"
                    )
            return True

        if cmd_name == "/acquire":
            if self.agent and cmd_arg:
                with self.console.status(f"[flux.evolving] Acquiring: {cmd_arg}..."):
                    result = self.agent.acquire_capability(cmd_arg)
                if result.get("success"):
                    self.console.print(Panel(
                        f"[green]Acquired: {result.get('capability', '?')}[/]\n"
                        f"Files: {result.get('files', [])}\n"
                        f"{result.get('description', '')}",
                        title="Capability Acquired",
                        border_style="green",
                    ))
                else:
                    self.console.print(
                        f"[flux.error]Failed: {result.get('reason', 'unknown')}[/]"
                    )
            else:
                self.console.print("[flux.warning]Usage: /acquire <description>[/]")
            return True

        if cmd == "/evolution":
            if self.agent and self.agent.evolution:
                status = self.agent.evolution.get_status()
                self.console.print(Panel(
                    f"Generation: {status.get('generation', 0)}\n"
                    f"Total modifications: {status.get('total_modifications', 0)}\n"
                    f"Success rate: {status.get('success_rate', 'N/A')}\n"
                    f"Capabilities acquired: {status.get('capabilities_acquired', 0)}\n"
                    f"Running: {status.get('running', False)}\n\n"
                    f"Recent improvements:\n" + "\n".join(
                        f"  Gen {imp.get('generation')}: {imp.get('improvement', '')[:70]}"
                        for imp in status.get("recent_improvements", [])[-5:]
                    ),
                    title="Evolution Status",
                    border_style="yellow",
                ))
                # Show git history of modifications
                if self.agent.self_modifier:
                    history = self.agent.self_modifier.get_evolution_history()
                    if history:
                        self.console.print("\n[bold]Git History:[/]")
                        for entry in history[:10]:
                            self.console.print(
                                f"  [dim]{entry['commit']}[/] {entry['message']}"
                            )
            return True

        if cmd_name == "/evolve-bg":
            if self.agent and self.agent.evolution:
                if cmd_arg == "start":
                    self.agent.evolution.start_background(self.agent.config.evolution_interval)
                    self.console.print("[flux.success]Background evolution started.[/]")
                elif cmd_arg == "stop":
                    self.agent.evolution.stop_background()
                    self.console.print("[flux.secondary]Background evolution stopped.[/]")
                else:
                    self.console.print("[flux.warning]Usage: /evolve-bg start|stop[/]")
            return True

        if cmd == "/rollback":
            if self.agent and self.agent.self_modifier:
                result = self.agent.self_modifier.rollback(1)
                if result.get("success"):
                    self.console.print("[flux.success]Rolled back last modification.[/]")
                else:
                    self.console.print(f"[flux.error]Rollback failed: {result.get('error')}[/]")
            return True

        if cmd_name == "/genetic":
            if self.agent and cmd_arg:
                parts = cmd_arg.split(maxsplit=1)
                if len(parts) == 2:
                    target_file, goal = parts
                    with self.console.status(f"[flux.evolving] Genetic optimization: {goal}..."):
                        result = self.agent.evolve_genetic(target_file, goal)
                    if result.get("success"):
                        self.console.print(Panel(
                            f"[green]Optimized: {target_file}[/]\n"
                            f"Variants tested: {result.get('variants_tested', 0)}\n"
                            f"Variants passed: {result.get('variants_passed', 0)}\n"
                            f"Best score: {result.get('best_score', 0):.2f}",
                            title="Genetic Optimization Complete",
                            border_style="green",
                        ))
                    else:
                        self.console.print(f"[flux.error]{result.get('error', 'failed')}[/]")
                else:
                    self.console.print("[flux.warning]Usage: /genetic <file> <goal>[/]")
            return True

        if cmd == "/goals":
            if self.agent:
                with self.console.status("[flux.thinking]Generating autonomous goals..."):
                    goals = self.agent.generate_goals()
                if goals:
                    self.console.print(Panel(
                        "\n".join(
                            f"[bold]{i+1}.[/] [{g.get('impact', '?')}] {g.get('goal', '?')}\n"
                            f"   Approach: {g.get('approach', '')[:80]}"
                            for i, g in enumerate(goals)
                        ),
                        title="Flux's Self-Set Goals",
                        border_style="yellow",
                    ))
                else:
                    self.console.print("[flux.warning]No goals generated.[/]")
            return True

        if cmd == "/pursue":
            if self.agent:
                with self.console.status("[flux.evolving] Pursuing autonomous goal..."):
                    result = self.agent.pursue_goal()
                if result.get("success"):
                    self.console.print(Panel(
                        f"[green]Goal: {result.get('goal', '?')}[/]\n"
                        f"Generation: {result.get('generation', '?')}\n"
                        f"Improvement: {result.get('improvement', '?')}",
                        title="Goal Achieved",
                        border_style="green",
                    ))
                else:
                    self.console.print(f"[flux.warning]{result.get('error', 'not achieved yet')}[/]")
            return True

        if cmd_name == "/swarm":
            if self.agent and cmd_arg:
                with self.console.status("[flux.evolving] Deploying agent swarm..."):
                    result = self.agent.swarm_solve(cmd_arg)
                if result.get("success"):
                    self.console.print(Panel(
                        f"[green]Result:[/] {result.get('result', '?')}\n\n"
                        f"Agents spawned: {result.get('agents_spawned', 0)}\n"
                        f"Agents succeeded: {result.get('agents_succeeded', 0)}\n"
                        f"Method: {result.get('method', '?')}\n"
                        f"Confidence: {result.get('confidence', 0):.0%}",
                        title="Swarm Intelligence Result",
                        border_style="green",
                    ))
                else:
                    self.console.print(f"[flux.error]Swarm: {result.get('error', 'failed')}[/]")
            else:
                self.console.print("[flux.warning]Usage: /swarm <task>[/]")
            return True

        if cmd == "/unleash":
            if self.agent and self.agent.evolution:
                self.console.print("[flux.evolving] UNLEASHING 10 rapid evolution cycles...[/]")
                successes = 0
                for i in range(10):
                    with self.console.status(f"[flux.evolving] Evolution cycle {i+1}/10..."):
                        result = self.agent.evolve_now()
                    if result.get("success"):
                        successes += 1
                        self.console.print(
                            f"  [green]Gen {result.get('generation')}: "
                            f"{result.get('improvement', 'evolved')}[/]"
                        )
                    else:
                        self.console.print(
                            f"  [dim]Gen {result.get('generation', '?')}: "
                            f"{result.get('error', 'no change')}[/]"
                        )
                self.console.print(
                    f"\n[flux.success]Unleash complete: {successes}/10 successful evolutions[/]"
                )
            return True

        if cmd == "/autoevolve":
            if not self._evolving:
                self._start_auto_evolution()
            else:
                self.console.print("[flux.warning]Ya esta evolucionando en background.[/]")
            return True

        if cmd_name == "/reason":
            if self.agent and cmd_arg:
                with self.console.status("[flux.thinking]Reasoning..."):
                    result = self.agent.reasoner.reason(cmd_arg)
                self.console.print(Panel(
                    f"**Conclusion:** {result.conclusion}\n\n"
                    f"**Confidence:** {result.confidence:.0%}\n"
                    f"**Verified:** {result.verified}\n"
                    f"**Rules fired:** {result.rules_fired}\n\n"
                    f"**Reasoning:** {result.neural_reasoning}",
                    title="Neurosymbolic Reasoning",
                    border_style="magenta",
                ))
            return True

        if cmd == "/consolidate":
            if self.agent:
                with self.console.status("[flux.thinking]Consolidating memories..."):
                    result = self.agent.consolidator.consolidate()
                self.console.print(f"[flux.success]Consolidation: {result}[/]")
            return True

        if cmd == "/reset":
            if self.agent:
                self.agent.working_memory.reset()
                self.agent.meta.reset()
                self.console.print("[flux.success]Working memory cleared.[/]")
            return True

        self.console.print(f"[flux.warning]Unknown command: {cmd_name}. Try /help[/]")
        return True

    def _start_auto_evolution(self) -> None:
        """Start background evolution that prints progress to terminal."""
        import threading

        if not self.agent or not self.agent.evolution:
            return

        def _evolution_loop():
            import time
            while self._evolving:
                try:
                    result = self.agent.evolution.evolve_once()
                    if result.get("success"):
                        self.console.print(
                            f"\n  [yellow][EVOLUCION Gen {result.get('generation', '?')}][/] "
                            f"{result.get('improvement', 'mejora aplicada')}"
                        )
                    else:
                        err = result.get("error", "")
                        if err and "No changes" not in err:
                            self.console.print(
                                f"\n  [dim][EVOLUCION] {err[:100]}[/]"
                            )
                except Exception as e:
                    self.console.print(f"\n  [dim][EVOLUCION error] {e}[/]")
                time.sleep(60)  # evolve every 60 seconds

        self._evolving = True
        self._evo_thread = threading.Thread(target=_evolution_loop, daemon=True)
        self._evo_thread.start()
        self.console.print("[flux.success]Evolucion autonoma activada (cada 60s)[/]")

    def run(self) -> None:
        """Main interaction loop with background evolution."""
        self.console.print(Text(BANNER, style="flux.primary"))
        self._init_agent()
        self._evolving = False
        self._evo_thread = None
        self.console.print()

        # Wire up live action display
        def show_action(msg: str):
            self.console.print(f"  [dim]{msg}[/]")

        if self.agent:
            self.agent.executor.on_action = show_action

        while True:
            try:
                user_input = self.console.input("[bold cyan]flux>[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                self._evolving = False
                if self.agent and self.agent.evolution:
                    self.agent.evolution.stop_background()
                self.console.print("\n[flux.secondary]Interrupted. Goodbye.[/]")
                break

            if not user_input:
                continue

            if user_input.startswith("/"):
                if not self._handle_command(user_input):
                    break
                continue

            # Special: if user asks for autonomous evolution, start it
            lower = user_input.lower()
            if any(kw in lower for kw in ["autoevolucion", "evoluciona solo", "evoluciona de forma autonoma", "evoluciones de manera indefinida"]):
                if not self._evolving:
                    self._start_auto_evolution()

            # Process through cognitive loop — show live progress
            self.console.print()
            try:
                self.console.print("[flux.thinking]Pensando...[/]")
                response = self.agent.think(user_input)

                if response.startswith("[I evolved"):
                    self.console.print(Panel(
                        Markdown(response),
                        title="Flux [evolved]",
                        border_style="yellow",
                        padding=(1, 2),
                    ))
                else:
                    self.console.print(Panel(
                        Markdown(response),
                        title="Flux",
                        border_style="cyan",
                        padding=(1, 2),
                    ))
            except Exception as e:
                self.console.print(f"[flux.error]Error: {e}[/]")

            self._show_status_compact()
            self.console.print()


def main():
    """Entry point for the Flux CLI."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Flux — Self-Evolving Cognitive AGI Architecture"
    )
    parser.add_argument(
        "--model", default="claude-opus-4-20250514",
        help="Claude model to use",
    )
    parser.add_argument(
        "--data-dir", default="./flux_data",
        help="Directory for persistent data",
    )
    parser.add_argument(
        "--no-memory", action="store_true",
        help="Disable memory systems",
    )
    parser.add_argument(
        "--no-tools", action="store_true",
        help="Disable tool use",
    )
    parser.add_argument(
        "--no-meta", action="store_true",
        help="Disable meta-cognition",
    )
    parser.add_argument(
        "--no-evolution", action="store_true",
        help="Disable self-evolution",
    )
    parser.add_argument(
        "--auto-evolve-bg", action="store_true",
        help="Enable continuous background evolution",
    )
    parser.add_argument(
        "--evolve-interval", type=int, default=300,
        help="Seconds between background evolution cycles (default: 300)",
    )

    args = parser.parse_args()

    config = FluxConfig(
        model=args.model,
        data_dir=args.data_dir,
        enable_memory=not args.no_memory,
        enable_tools=not args.no_tools,
        enable_meta_cognition=not args.no_meta,
        enable_evolution=not args.no_evolution,
        background_evolution=args.auto_evolve_bg,
        evolution_interval=args.evolve_interval,
    )

    cli = FluxCLI(config)
    cli.run()


if __name__ == "__main__":
    main()
