defmodule Atelier.Runtime.LangChain.ConformanceTest do
  @moduledoc """
  This adapter against the contract every adapter is held to.

  The suite is `Atelier.Test.RuntimeConformance`, in `atelier`, because what it
  asserts is the library's rather than this framework's. What is this
  framework's — a chain, its callbacks, what it does with a fallback — is in the
  other files here.
  """

  use Atelier.Test.RuntimeConformance,
    runtime: Atelier.Runtime.LangChain,
    model: Atelier.Runtime.LangChain.TestModel
end
