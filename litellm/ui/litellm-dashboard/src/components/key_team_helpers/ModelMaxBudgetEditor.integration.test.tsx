import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen } from "../../../tests/test-utils";
import { ModelMaxBudgetEditor, type ModelMaxBudget } from "./ModelMaxBudgetEditor";

const STORED: ModelMaxBudget = { "gpt-4o": { budget_limit: 5, time_period: "30d" } };

const renderEditor = (value: ModelMaxBudget = STORED) =>
  renderWithProviders(
    <ModelMaxBudgetEditor value={value} onChange={vi.fn()} availableModels={["gpt-4o", "claude-opus-4-8"]} />,
  );

const addButton = () => screen.getByRole("button", { name: /Add Model Budget/i });

describe("ModelMaxBudgetEditor", () => {
  it("shows the stored budgets with every control usable", () => {
    renderEditor();

    expect(screen.getByPlaceholderText("Max Budget")).toHaveValue(5);
    expect(screen.getByPlaceholderText("Max Budget")).toBeEnabled();
    expect(addButton()).toBeEnabled();
  });

  it("leaves the empty state usable", () => {
    renderEditor({});

    expect(addButton()).toBeEnabled();
  });
});

describe("ModelMaxBudgetEditor model families", () => {
  it("stores a typed pattern that matches no listed model as one budget entry", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    renderWithProviders(
      <ModelMaxBudgetEditor
        value={{}}
        onChange={onChange}
        availableModels={["gpt-4o", "claude-opus-4-8"]}
      />,
    );

    await user.click(addButton());
    const modelField = screen.getByPlaceholderText("Select model");
    await user.type(modelField, "claude-opus*");
    await user.click(await screen.findByRole("option", { name: /claude-opus\*/ }));
    fireEvent.change(screen.getByPlaceholderText("Max Budget"), { target: { value: "10" } });

    expect(onChange).toHaveBeenLastCalledWith({ "claude-opus*": { budget_limit: 10, time_period: "30d" } });
  });

  it("does not offer a typed pattern that another row already budgets", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <ModelMaxBudgetEditor
        value={{ "claude-opus*": { budget_limit: 10, time_period: "1d" } }}
        onChange={vi.fn()}
        availableModels={["gpt-4o", "claude-opus-4-8"]}
      />,
    );

    await user.click(addButton());
    const [, newRowModelField] = screen.getAllByPlaceholderText("Select model");
    await user.type(newRowModelField, "claude-opus*");

    expect(screen.queryByRole("option", { name: /claude-opus\*/ })).not.toBeInTheDocument();
    await user.clear(newRowModelField);
    await user.type(newRowModelField, "claude-sonnet*");
    expect(await screen.findByRole("option", { name: /claude-sonnet\*/ })).toBeInTheDocument();
  });

  it("does not offer a typed name that is neither listed nor a pattern", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <ModelMaxBudgetEditor
        value={{}}
        onChange={vi.fn()}
        availableModels={["gpt-4o", "claude-opus-4-8"]}
      />,
    );

    await user.click(addButton());
    await user.type(screen.getByPlaceholderText("Select model"), "claude-opsu-4-8");

    expect(screen.queryByRole("option", { name: /claude-opsu-4-8/ })).not.toBeInTheDocument();
    expect(screen.getByText("No models found")).toBeInTheDocument();
  });
});
