defmodule Atelier.Runtime.LangChain.BoundaryTest do
  @moduledoc """
  The LangChain adapter against its own boundary.

  It depends on `atelier` and on LangChain. Not on Sagents — `atelier_sagents`
  depends on *this*, and an adapter that knew about the one built on top of it
  would be a dependency pointing both ways.
  """

  use Atelier.Test.Boundary,
    forbidden: [
      {~r/(?:alias|import|use)\s+Sagents\b/, "Sagents — that adapter depends on this one"},
      {~r/(?:alias|import|use)\s+Atelier\.Runtime\.Sagents\b/,
       "the Sagents adapter — it depends on this one"},
      {~r/(?:alias|import|use)\s+Phoenix\.Component\b/, "Phoenix — an adapter has no screens"}
    ]
end
