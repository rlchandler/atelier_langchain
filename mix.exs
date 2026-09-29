defmodule AtelierLangChain.MixProject do
  use Mix.Project

  @version "0.1.0-dev"
  @description "The LangChain runtime adapter: builds a chain from a definition, " <>
                 "runs it, binds its tools, and records what it did."

  def project do
    [
      app: :atelier_langchain,
      version: @version,
      elixir: "~> 1.15",
      elixirc_paths: elixirc_paths(Mix.env()),
      elixirc_options: [warnings_as_errors: true],
      build_path: "../../_build",
      config_path: "../../config/config.exs",
      deps_path: "../../deps",
      lockfile: "../../mix.lock",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      aliases: aliases(),
      description: @description,
      package: package(),
      name: "Atelier.LangChain"
    ]
  end

  def application do
    [extra_applications: [:logger]]
  end

  # The rows this adapter is tested against are `atelier`'s, compiled into its
  # own build in the test environment. One seed, from the dependency.
  defp elixirc_paths(:test), do: ["lib", "test/support"]
  defp elixirc_paths(_env), do: ["lib"]

  defp aliases do
    [
      test: [
        "ecto.create --quiet -r Atelier.TestRepo",
        "ecto.migrate --quiet -r Atelier.TestRepo",
        "test"
      ]
    ]
  end

  # LangChain is required, not optional: this package is the adapter, and a
  # build of it without the framework would be a package that cannot do the one
  # thing it is for.
  #
  defp deps do
    [
      {:atelier, in_umbrella: true},
      {:langchain, "~> 0.4"},
      {:postgrex, ">= 0.0.0", only: :test}
    ]
  end

  defp package do
    [
      licenses: ["Apache-2.0"],
      links: %{"GitHub" => "https://github.com/example/atelier"},
      files: ~w(lib mix.exs LICENSE)
    ]
  end
end
