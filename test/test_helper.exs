# Each package's suite says which framework its host has, because they share a
# node: `mix test` at the umbrella root runs every suite in one BEAM, so
# whichever ran last would otherwise decide for everybody.
# This package *is* the adapter, so its suite runs the real one.
Application.put_env(:atelier, :runtime, Atelier.Runtime.LangChain)

# The adapter's suite runs real definitions through a real chain, so it needs
# the same repo and seed the control plane's suite uses.
:ok = Atelier.Test.Tree.start()

Ecto.Adapters.SQL.Sandbox.mode(Atelier.TestRepo, :manual)

ExUnit.start()
